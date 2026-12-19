import os
from typing import Callable
import torch
from typing import Optional, List
from datasets import load_from_disk, concatenate_datasets
import itertools
import numpy as np
import random
from torch.utils.data import IterableDataset, DataLoader
from transformers import GPT2TokenizerFast, AutoTokenizer
from datasets import load_dataset
from datasets.distributed import split_dataset_by_node
import logging

logger = logging.getLogger(__name__)


def take_circular(iterable, start, stop):
    cycle = itertools.cycle(iterable)
    return itertools.islice(cycle, start, stop)


def _lengths_of(tokenizer):
    """The token count of each text, as `tokenize_function` would tokenize it.

    For the exact data skip (AbstractDataset._fast_forward), which needs only
    lengths: the Rust tokenizer encodes the batch on all cores and the counts are
    read off its encodings, with no Python list of ids built. Measured on a LEM CPU
    node (16 cores, FineWeb): encode_batch_fast in calls of 8,000 documents counts
    6.6M tokens/s; encode_batch in calls of 1,000, as the ordinary path tokenizes,
    3.3M. Long documents take one thread each, so small calls leave cores idle.
    """

    rust = tokenizer._tokenizer
    # encode_batch_fast (tokenizers >= 0.20) skips the character offsets, which
    # no length depends on.
    encode = getattr(rust, "encode_batch_fast", rust.encode_batch)

    def lengths(texts):
        encodings = encode(
            [text + tokenizer.eos_token for text in texts], add_special_tokens=True
        )
        return [len(encoding) for encoding in encodings]

    return lengths


def gpt2_tokenize_fn():
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    def tokenize_function(examples):
        texts = [text + tokenizer.eos_token for text in examples["text"]]
        batch_encodings = tokenizer(
            texts,
            truncation=False,
            max_length=int(1e10),
        )
        return batch_encodings

    tokenize_function.lengths = _lengths_of(tokenizer)
    return tokenize_function


def gpt_neox_tokenize_fn():
    """GPT-NeoX tokenizer (EleutherAI/gpt-neox-20b): ~50k vocab, ungated repo.

    len(tokenizer) is 50277 (max id 50276); model configs pad the embedding to
    50304, the next multiple of 128. See configs/_model/h_balanced/base.yaml.
    """
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")

    def tokenize_function(examples):
        texts = [text + tokenizer.eos_token for text in examples["text"]]
        batch_encodings = tokenizer(
            texts,
            truncation=False,
            max_length=int(1e10),
        )
        return batch_encodings

    tokenize_function.lengths = _lengths_of(tokenizer)
    return tokenize_function


class AbstractDataset(IterableDataset):

    def __init__(
        self,
        sequence_length,
        tokenize_fn: Callable,
        path: Optional[str] = None,
        split: Optional[str] = None,
        seed: Optional[int] = None,
        use_new_sampling_method: bool = True,
        shuffle: bool = True,
        world_size_independent: bool = False,
        max_samples: Optional[int] = None,
    ):
        self.max_samples = max_samples
        # Default to a single process when the launcher has not set the env --
        # int(os.environ.get(...)) of a missing var is int(None), a TypeError
        # that names neither the variable nor the fix. Found by the stage-3
        # entropy preflight probe, which builds a dataloader outside main.py.
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.rng = random.Random(seed)
        self.sequence_length = sequence_length
        self.tokenize_fn = tokenize_fn
        self.path = path
        self.split = split
        self.seed = seed
        self.use_new_sampling_method = use_new_sampling_method
        self.shuffle = shuffle
        self.world_size_independent = world_size_independent
        self._cached_samples = None

    # Documents tokenized together: HF IterableDataset.map(batched=True)'s default
    # batch, which this replaces. Tokenization is per document, so the grouping
    # changes nothing but speed.
    TOKENIZE_BATCH = 1000
    # Documents per tokenizer call in the skip, which keeps no ids: larger calls
    # keep every core busy past the long documents, which one thread each takes.
    LENGTHS_BATCH = 8000
    # Set by the trainer when a run continues: how many global batches of this
    # stream the run has already trained on (Trainer._batches_from_start_step).
    skip_batches = 0
    # Set by get_dataloader: the samples one batch takes from a worker.
    items_per_batch = None

    def raw_documents(self):
        """The shuffled stream of raw documents, epoch after epoch."""
        epoch = 0
        while True:
            self.raw_stream.set_epoch(epoch)
            yield from self.raw_stream
            epoch += 1

    def get_infinite_sampler(self, documents=None):
        """Tokenized documents, in stream order.

        Tokenizing here rather than in an HF `map` keeps one iterator of raw
        documents under both the packer and the fast skip, so a skip can hand the
        packer the stream exactly where it stopped.
        """
        documents = self.raw_documents() if documents is None else documents
        while True:
            batch = list(itertools.islice(documents, self.TOKENIZE_BATCH))
            if not batch:
                return
            encodings = self.tokenize_fn({"text": [doc["text"] for doc in batch]})
            for ids in encodings["input_ids"]:
                yield {"input_ids": ids}

    def _fast_forward(self, documents, n_samples):
        """Pass over the documents the next `n_samples` packer samples would use.

        Exactly what `sample_packer` consumes -- the same documents, the same draws
        from `self.rng` -- found from token lengths alone, which the Rust tokenizer
        counts on all cores without building lists of ids. At a sample boundary the
        packer's buffer is empty, so nothing else carries over. Returns the documents
        from the first one the next sample takes.
        """
        lengths_of = getattr(self.tokenize_fn, "lengths", None) or (
            lambda texts: [
                len(ids) for ids in self.tokenize_fn({"text": texts})["input_ids"]
            ]
        )
        produced = filled = 0
        while True:
            batch = list(itertools.islice(documents, self.LENGTHS_BATCH))
            if not batch:
                return iter(())
            texts = [doc["text"] for doc in batch]
            for index, length in enumerate(lengths_of(texts)):
                if filled == 0:
                    length -= self.rng.randint(0, length - 1)
                filled += length
                if filled >= self.sequence_length:
                    produced += 1
                    filled = 0
                    if produced == n_samples:
                        return itertools.chain(batch[index + 1 :], documents)

    def _skipped_items(self):
        """How many samples this worker's share of the skipped batches holds.

        The DataLoader hands batch b to worker b % num_workers, so a worker's share
        of the first `skip_batches` is every num_workers-th batch from its id.
        """
        if not self.skip_batches:
            return 0
        if self.items_per_batch is None:
            raise ValueError(
                "skip_batches needs items_per_batch (get_dataloader sets it)"
            )
        worker = torch.utils.data.get_worker_info()
        worker_id, workers = (worker.id, worker.num_workers) if worker else (0, 1)
        return len(range(worker_id, self.skip_batches, workers)) * self.items_per_batch

    def sample_packer(self, documents=None, skip=0):
        """Training samples packed from the documents; the first `skip` are passed
        over -- by token lengths alone with the new sampling method, by packing
        them with the old one."""
        buffer: List[int] = []
        documents = self.raw_documents() if documents is None else documents
        if skip and self.use_new_sampling_method:
            documents = self._fast_forward(documents, skip)
            skip = 0
        sampler = iter(self.get_infinite_sampler(documents))
        if skip:
            yield from itertools.islice(self._old_packer(buffer, sampler), skip, None)
            return
        if self.use_new_sampling_method:

            while True:
                sample = next(sampler)["input_ids"]

                if len(buffer) == 0:
                    rand_num = self.rng.randint(0, len(sample) - 1)
                    sample = sample[rand_num:]

                buffer.extend(sample)

                if len(buffer) >= self.sequence_length:
                    yield buffer[: self.sequence_length]
                    buffer = []
        else:
            yield from self._old_packer(buffer, sampler)

    def _old_packer(self, buffer, sampler):
        """use_new_sampling_method=False: a random window over several documents."""
        document_lengths: List[int] = []
        while True:
            tokens = next(sampler)["input_ids"]
            buffer.extend(tokens)

            document_lengths.append(len(tokens))
            if (sum(document_lengths) - max(document_lengths)) > self.sequence_length:
                sample_start = self.rng.randint(0, len(buffer) - 1)
                sample_end = sample_start + self.sequence_length
                input_ids = list(take_circular(buffer, sample_start, sample_end))
                yield input_ids
                buffer, document_lengths = [], []

    def __iter__(self):
        """Restart the stream.

        Reseeding here is what makes a fresh iterator replay from the beginning, which
        the resume path depends on. `max_samples` caps the stream, turning an otherwise
        endless packer into a fixed, finite set -- an eval set has to be the *same*
        samples every time it is measured, or the number moves for reasons that have
        nothing to do with the model.

        The cap goes on before the per-rank stride, not after. After the stride each
        rank yields `max_samples` samples out of its own substream, so the set the job
        actually scores is `max_samples * world_size` and changes with the GPU count --
        which is the dependence the eval set exists to remove. Capping first and
        striding second makes the union across ranks exactly `max_samples`, the same
        samples at any world size.

        A capped stream is packed once and then replayed from memory, so later passes
        skip reading and tokenizing the data.
        """
        self._check_the_cap_can_be_honoured()
        if self._cached_samples is not None:
            return (sample.tolist() for sample in self._cached_samples)
        self.rng.seed(self.seed)
        # A continuing run (documents/notes/ame_inference_plan.md, R4): this worker
        # passes over its share of the batches already trained on -- exactly, by
        # token lengths -- and yields a placeholder per skipped sample, so the
        # DataLoader's batches keep their order across workers and the trainer
        # drops the skipped ones at no cost.
        skipped = 0 if self.max_samples is not None else self._skipped_items()
        stride = self.world_size if self.world_size_independent else 1
        stream = self.sample_packer(skip=skipped * stride)
        if self.long_rows is not None or self.split_rows is not None:
            if skipped:
                raise NotImplementedError(
                    "long_rows and split_rows do not continue a run: start it "
                    "again (trainer.checkpoint.resume: null)"
                )
            stream = self._reshape_rows(stream)
        if self.max_samples is not None:
            stream = itertools.islice(stream, self.max_samples)
        if self.world_size_independent:
            stream = itertools.islice(stream, self.rank, None, self.world_size)
        if self.max_samples is None:
            if skipped:
                stream = itertools.chain(itertools.repeat(None, skipped), stream)
            return stream
        # int32 is 4 bytes per token: 8192 x 1024 split over 4 ranks is 8 MiB per rank.
        samples = [np.asarray(sample, dtype=np.int32) for sample in stream]
        self._cached_samples = np.array(samples, dtype=np.int32).reshape(
            -1, self.sequence_length
        )
        logger.info(
            f"Cached {len(self._cached_samples)} samples of the capped stream "
            f"({self._cached_samples.nbytes / 2**20:.1f} MiB)"
        )
        return (sample.tolist() for sample in self._cached_samples)

    # Context extension (documents/notes/context_extension.md, "Data: the long
    # rows"): rows taken inside long documents, mixed into the packed stream, and
    # rows cut into shorter ones for the controls. Both unset: today's stream.
    long_rows = None
    split_rows = None
    row_length = None

    def _reshape_rows(self, packed):
        rows = packed
        if self.long_rows is not None:
            rows = self._interleave_long_rows(rows)
        if self.split_rows is not None:
            rows = self._split(rows)
        return rows

    def _long_windows(self):
        """The long windows, `[windows, sequence_length]` uint16, memory-mapped.

        Opened in the worker that reads them: a memmap pickled into a DataLoader
        worker would travel as a full in-memory copy.
        """
        path = self.long_rows["path"]
        windows = np.memmap(path, dtype=np.uint16, mode="r")
        if windows.size % self.sequence_length:
            raise ValueError(
                f"long_rows {path}: {windows.size} tokens are not whole rows of "
                f"{self.sequence_length}"
            )
        return windows.reshape(-1, self.sequence_length)

    def _interleave_long_rows(self, packed):
        """Row r of this worker's stream is a long window when pattern[r % len],
        otherwise the packer's next row. Worker w of W takes the windows w, w + W,
        w + 2W, ... in file order, so every rank's copy of worker w yields the same
        rows and the per-GPU stride after this keeps a step's rows at any GPU count.
        """
        windows = self._long_windows()
        pattern = [bool(p) for p in self.long_rows["pattern"]]
        worker = torch.utils.data.get_worker_info()
        worker_id, workers = (worker.id, worker.num_workers) if worker else (0, 1)
        index = worker_id
        for row in itertools.count():
            if not pattern[row % len(pattern)]:
                yield next(packed)
                continue
            if index >= len(windows):
                raise RuntimeError(
                    f"long_rows: worker {worker_id} of {workers} has used every one "
                    f"of its windows in {self.long_rows['path']} ({len(windows)} in "
                    f"all); build more"
                )
            yield windows[index].astype(np.int64).tolist()
            index += workers

    def _split(self, rows):
        """Each row of k*(L-1)+1 tokens as k rows of L, overlapping by one token so
        that every target of the long row is a target of exactly one short row."""
        length, k = self.row_length, self.split_rows
        step = length - 1
        for row in rows:
            if len(row) != k * step + 1:
                raise ValueError(
                    f"split_rows={k} cuts rows of {k * step + 1} tokens, got {len(row)}"
                )
            for i in range(k):
                yield row[i * step : i * step + length]

    def _check_the_cap_can_be_honoured(self):
        """`max_samples` is a budget for the whole job, and two settings silently break
        that. Both are a multiplication, not an error, so they would show up only as an
        eval number that moved when the launch did.
        """
        if self.max_samples is None:
            return

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None and worker_info.num_workers > 1:
            # to_iterable_dataset shards by worker, so workers do not duplicate rows --
            # but each one runs this __iter__ and applies its own cap, so the job reads
            # max_samples * num_workers. A fixed eval set needs num_workers: 0.
            raise ValueError(
                f"max_samples={self.max_samples} with num_workers="
                f"{worker_info.num_workers}: each worker applies the cap to its own "
                f"shard, so the set read is {self.max_samples * worker_info.num_workers}"
                f", not {self.max_samples}. Set num_workers: 0 on this dataloader."
            )

        if not self.world_size_independent and self.world_size > 1:
            # split_dataset_by_node already gave this rank a disjoint shard, so there is
            # no shared stream to cap -- every rank would take max_samples from a
            # different slice.
            raise ValueError(
                f"max_samples={self.max_samples} needs world_size_independent=True; "
                f"with False each of the {self.world_size} ranks is handed a different "
                f"shard and caps that, so the set read is "
                f"{self.max_samples * self.world_size}, not {self.max_samples}."
            )


class FineWebEduDataset(AbstractDataset):

    BUFFER_SIZE = 10000
    NUM_SHARDS = 64

    def __init__(
        self,
        sequence_length,
        tokenize_fn: Callable,
        path: Optional[str] = None,
        split: Optional[str] = None,
        seed: Optional[int] = None,
        use_new_sampling_method: bool = True,
        shuffle: bool = True,
        world_size_independent: bool = False,
        max_samples: Optional[int] = None,
        holdout: Optional[str] = None,
        holdout_rows: int = 262144,
        long_rows: Optional[dict] = None,
        split_rows: Optional[int] = None,
    ):
        """holdout carves a disjoint evaluation slice out of a single directory.

        fineweb ships only a `train` directory -- no validation split was ever
        downloaded -- so eval was pointed at the training data and scored the batches
        the model was training on. There is no second directory to point at, but there
        is no need for one: rows can be reserved. The rows are cut into NUM_SHARDS
        equal segments and the end of each segment is held out, so eval spans every
        part of the corpus rather than one tail (which is one crawl, and an easy one).
        Pass holdout="train" for the rest of each segment and holdout="eval" for the
        held-out ends. Both cut at the same places, so they are disjoint by
        construction.

        The reserve is a fixed number of rows rather than a fraction, so the eval set
        does not grow with the corpus: an eval number is only comparable across runs if
        it is measured on the same data, and a fraction of a changing dataset is not.

        holdout=None uses every row, for callers that genuinely want the whole dataset.

        Two options for a context extension (documents/notes/context_extension.md,
        "Data: the long rows"); unset, the stream is today's, bit for bit:

        - long_rows={path, pattern}: windows from long documents
          (scripts/build_long_docs.py), a uint16 file of rows of the packer's length,
          mixed into the packed rows by `pattern`, e.g. [true, true, false];
        - split_rows=k: the packer and the long windows make rows of
          k*(sequence_length-1)+1 tokens, and each is cut into k rows of
          sequence_length -- the same tokens in shorter rows, for the controls.
        """
        self.holdout = holdout
        self.holdout_rows = holdout_rows
        self.row_length = sequence_length
        if split_rows is not None:
            if type(split_rows) is not int or split_rows < 2:
                raise ValueError(
                    f"split_rows must be an integer >= 2, got {split_rows!r}"
                )
            # The packer's rows: k short rows' worth of targets plus one token.
            sequence_length = split_rows * (sequence_length - 1) + 1
        if long_rows is not None:
            long_rows = dict(long_rows)
            if set(long_rows) != {"path", "pattern"} or not any(long_rows["pattern"]):
                raise ValueError(
                    "long_rows takes {path, pattern}, with at least one true in the "
                    f"pattern; got {long_rows}"
                )
        if (
            long_rows is not None or split_rows is not None
        ) and max_samples is not None:
            raise ValueError(
                "long_rows and split_rows are for training streams, not for a capped "
                "eval set (max_samples)"
            )
        self.long_rows = long_rows
        self.split_rows = split_rows
        super().__init__(
            sequence_length,
            tokenize_fn,
            path,
            split,
            seed,
            use_new_sampling_method,
            shuffle,
            world_size_independent,
            max_samples,
        )
        self._load_dataset(path, seed, tokenize_fn, shuffle)

    def _holdout_split(self, hf_dataset):
        if self.holdout is None:
            return hf_dataset
        if self.holdout not in ("train", "eval"):
            raise ValueError(
                f"holdout must be None, 'train' or 'eval', got {self.holdout!r}"
            )
        if self.holdout_rows < 1:
            raise ValueError(f"holdout_rows must be >= 1, got {self.holdout_rows}")

        total = len(hf_dataset)
        if self.holdout_rows >= total:
            raise ValueError(
                f"holdout_rows {self.holdout_rows} leaves no training rows in a "
                f"dataset of {total}. The default is sized for the full fineweb "
                f"(1.27e9 rows); on a sampled or local copy, override it on both "
                f"dataloaders -- they must agree or the slices stop being disjoint: "
                f"trainer.train_dataloader.dataset.holdout_rows=N "
                f"trainer.eval_dataloader.dataset.holdout_rows=N"
            )
        n_segments = min(self.NUM_SHARDS, total)
        per_segment, extra = divmod(self.holdout_rows, n_segments)
        parts = []
        for index in range(n_segments):
            # Contiguous shard and select only slice the Arrow table: no index, no copy.
            segment = hf_dataset.shard(n_segments, index, contiguous=True)
            cut = len(segment) - per_segment - (1 if index < extra else 0)
            if self.holdout == "train":
                rows = range(cut)
            else:
                rows = range(cut, len(segment))
            if len(rows) > 0:
                parts.append(segment.select(rows))
        selected = concatenate_datasets(parts)

        if self.holdout == "eval":
            # Row-level order so every eval batch mixes all segments; in memory, never on disk.
            selected = selected.shuffle(seed=self.seed, keep_in_memory=True)
        logger.info(
            f"holdout='{self.holdout}': {len(selected)} of {total} rows, "
            f"from {n_segments} segments"
        )
        return selected

    def _load_dataset(self, path, seed, tokenize_fn, shuffle: bool):
        if path is None:
            raise ValueError("Path to dataset must be provided for FineWebEduDataset")
        else:
            logger.debug(f"Loading dataset from path '{path}'")
            hf_dataset = load_from_disk(path)
            hf_dataset = self._holdout_split(hf_dataset)
            # Only the text is read. Dropping the other columns keeps every row
            # and its place, and spares the stream converting nine more per
            # document: on LEM 0.15 ms a document with all ten, 0.04 with the text.
            hf_dataset = hf_dataset.select_columns(["text"])
            hf_dataset = hf_dataset.to_iterable_dataset(
                num_shards=min(self.NUM_SHARDS, len(hf_dataset))
            )

        if not self.world_size_independent:
            hf_dataset = split_dataset_by_node(
                hf_dataset, rank=self.rank, world_size=self.world_size
            )

        if shuffle:
            hf_dataset = hf_dataset.shuffle(buffer_size=self.BUFFER_SIZE, seed=seed)

        # Tokenized by AbstractDataset.get_infinite_sampler, not an HF map.
        self.raw_stream = hf_dataset


class C4Dataset(AbstractDataset):
    """
    world_size_independent - if True, we take the whole dataset and take every 'mod rank' element. If world_size == 1 it does not matter.
    shuffle - if True, we shuffle the dataset independently on each rank part (unless world_size_independent is True)


    world_size_independent should be 'True' for tests, for eval, and for any training
    whose data must not depend on the GPU count -- fineweb's train loader sets it since
    2026-11-26. Every rank then reads and tokenizes the whole stream.
    """

    BUFFER_SIZE = 10000
    NUM_SHARDS = 64

    def __init__(
        self,
        sequence_length,
        tokenize_fn: Callable,
        path: Optional[str] = None,
        split: Optional[str] = None,
        seed: Optional[int] = None,
        use_new_sampling_method: bool = True,
        shuffle: bool = True,
        world_size_independent: bool = False,
        max_samples: Optional[int] = None,
    ):
        super().__init__(
            sequence_length,
            tokenize_fn,
            path,
            split,
            seed,
            use_new_sampling_method,
            shuffle,
            world_size_independent,
            max_samples,
        )
        self._load_dataset(path, split, seed, tokenize_fn, shuffle)

    def _load_dataset(self, path, split, seed, tokenize_fn, shuffle: bool):
        if path is None:
            logger.debug(
                f"Loading 'allenai/c4' dataset from HuggingFace with split={split}"
            )
            hf_dataset = load_dataset(
                "allenai/c4",
                "en",
                split=split,
                streaming=True,
                trust_remote_code=True,
            )
        else:
            logger.debug(f"Loading dataset from path '{path}'")
            hf_dataset = load_from_disk(path)
            hf_dataset = hf_dataset.to_iterable_dataset(num_shards=self.NUM_SHARDS)
        # Only the text is read (see FineWebEduDataset._load_dataset).
        hf_dataset = hf_dataset.select_columns(["text"])

        if not self.world_size_independent:
            hf_dataset = split_dataset_by_node(
                hf_dataset, rank=self.rank, world_size=self.world_size
            )

        if shuffle:
            hf_dataset = hf_dataset.shuffle(buffer_size=self.BUFFER_SIZE, seed=seed)

        # Tokenized by AbstractDataset.get_infinite_sampler, not an HF map.
        self.raw_stream = hf_dataset


def collate_wrapper(examples):
    if examples[0] is None:
        # A batch a continuing run already trained on (AbstractDataset.__iter__).
        return None
    return torch.from_numpy(np.array(examples))


def get_dataloader(
    dataset: AbstractDataset,
    total_batch_size: int,
    num_workers: int,
    collate_fn: Callable = collate_wrapper,
):
    """`total_batch_size` is the global batch: one optimizer step trains on that many
    sequences, split evenly over the GPUs. With a world_size_independent dataset each
    GPU's share is a stride over one stream, so the step's sequences are the same at
    any GPU count; the trainer then cuts a GPU's share into gradient_accumulation_steps
    equal micro-batches, which does not change them either."""
    # Same default as AbstractDataset: a dataloader built outside a launcher
    # (probe, notebook) is a single process.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if total_batch_size % world_size:
        # Floor division used to drop the remainder silently: 512 on 3 GPUs loaded
        # 170 each, and every step trained on 510 sequences.
        raise ValueError(
            f"common.batch_size={total_batch_size} does not split evenly over "
            f"{world_size} GPUs: each would load {total_batch_size // world_size} and "
            f"a step would train on {total_batch_size // world_size * world_size} "
            f"sequences, not {total_batch_size}. Use a multiple of the GPU count."
        )
    batch_size_per_device = total_batch_size // world_size
    logger.debug(f"Batch size per device: {batch_size_per_device}")
    logger.debug(f"Total: {total_batch_size}")

    if isinstance(dataset, AbstractDataset):
        dataset.items_per_batch = batch_size_per_device

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size_per_device,
        collate_fn=collate_fn,
        pin_memory=True,
        num_workers=num_workers,
    )

    return dataloader
