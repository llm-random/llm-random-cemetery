"""R4: the exact data skip, made fast (Maciej's decision of 2026-11-27).

documents/notes/ame_inference_plan.md, P0 step 15. A continuing run passes over the
batches it already trained on. The skip stays exact -- the same documents, tokens and
packer draws -- but runs on token lengths alone, which the Rust tokenizer counts on
all cores without building lists of ids. Checked on the local data:

- the lengths are the lengths full tokenization gives;
- the stream -- now read from the text column alone and tokenized by the dataset
  instead of an HF map -- is the old pipeline's, rebuilt from the files, through
  both the C4 and the FineWeb loader;
- the batches after a skip are the uninterrupted run's, through a real DataLoader,
  with 0 or 2 workers, at 1 or 4 ranks (world_size_independent), odd or even skips.

On LEM's FineWeb the same two equalities held at batch 600 (P0 step 15's record).
"""

import itertools
import os
import random

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO_ROOT, "data")
pytestmark = pytest.mark.skipif(
    not os.path.isdir(DATA), reason="local dummy dataset not present"
)
SEQ = 16


@pytest.fixture(scope="module")
def tokenize_fn():
    from src.core.datasets import gpt_neox_tokenize_fn

    return gpt_neox_tokenize_fn()


def dataset(
    tokenize_fn, monkeypatch, world_size=1, rank=0, independent=False, kind="c4"
):
    from src.core.datasets import C4Dataset, FineWebEduDataset

    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    monkeypatch.setenv("RANK", str(rank))
    common = dict(
        sequence_length=SEQ,
        tokenize_fn=tokenize_fn,
        path=DATA,
        split="train",
        seed=123,
        use_new_sampling_method=True,
        shuffle=True,
        world_size_independent=independent,
    )
    if kind == "fineweb":
        # The standard runs' loader, with its holdout cut sized for 300 rows.
        return FineWebEduDataset(**common, holdout="train", holdout_rows=20)
    return C4Dataset(**common)


def old_mapped_stream(data, tokenize_fn):
    """The pipeline before R4 (ame_export e6a9f8e1), rebuilt from the files: every
    column, tokenized by an HF map(batched=True) after the shuffle."""
    from datasets import load_from_disk
    from datasets.distributed import split_dataset_by_node

    hf_dataset = load_from_disk(DATA)
    if hasattr(data, "_holdout_split"):
        hf_dataset = data._holdout_split(hf_dataset)
        hf_dataset = hf_dataset.to_iterable_dataset(
            num_shards=min(data.NUM_SHARDS, len(hf_dataset))
        )
    else:
        hf_dataset = hf_dataset.to_iterable_dataset(num_shards=data.NUM_SHARDS)
    if not data.world_size_independent:
        hf_dataset = split_dataset_by_node(
            hf_dataset, rank=data.rank, world_size=data.world_size
        )
    hf_dataset = hf_dataset.shuffle(buffer_size=data.BUFFER_SIZE, seed=data.seed)
    return hf_dataset.map(tokenize_fn, batched=True)


def test_the_lengths_are_full_tokenization_s(tokenize_fn, monkeypatch):
    texts = [
        doc["text"]
        for doc in itertools.islice(
            dataset(tokenize_fn, monkeypatch).raw_documents(), 300
        )
    ]
    full = [len(ids) for ids in tokenize_fn({"text": texts})["input_ids"]]
    assert tokenize_fn.lengths(texts) == full


@pytest.mark.parametrize("kind", ["c4", "fineweb"])
def test_the_stream_is_the_old_hf_map_stream(tokenize_fn, monkeypatch, kind):
    """The packer used to read an HF `map(tokenize_fn, batched=True)` of the
    shuffled stream with every column; tokenizing in the dataset, from the text
    column alone, must not move a single token."""
    data = dataset(tokenize_fn, monkeypatch, kind=kind)
    new = [list(s) for s in itertools.islice(iter(data), 400)]

    mapped = old_mapped_stream(
        dataset(tokenize_fn, monkeypatch, kind=kind), tokenize_fn
    )

    def old_sampler():
        epoch = 0
        while True:
            mapped.set_epoch(epoch)
            yield from mapped
            epoch += 1

    rng, buffer, old = random.Random(123), [], []
    for doc in old_sampler():
        sample = doc["input_ids"]
        if not buffer:
            sample = sample[rng.randint(0, len(sample) - 1) :]
        buffer.extend(sample)
        if len(buffer) >= SEQ:
            old.append(buffer[:SEQ])
            buffer = []
            if len(old) == len(new):
                break
    assert new == old


def test_only_the_text_column_is_read(tokenize_fn, monkeypatch):
    for kind in ("c4", "fineweb"):
        data = dataset(tokenize_fn, monkeypatch, kind=kind)
        assert list(data.raw_stream.features) == ["text"]


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("ranks, rank", [(1, 0), (4, 1)])
@pytest.mark.parametrize("skip", [6, 7])
def test_the_batches_after_a_skip_are_the_uninterrupted_ones(
    tokenize_fn, monkeypatch, workers, ranks, rank, skip
):
    from src.core.datasets import get_dataloader

    def loader(skip_batches=0):
        data = dataset(
            tokenize_fn, monkeypatch, world_size=ranks, rank=rank, independent=ranks > 1
        )
        built = get_dataloader(data, total_batch_size=2 * ranks, num_workers=workers)
        data.skip_batches = skip_batches
        return built

    follow = 5
    straight = [b.tolist() for b in itertools.islice(loader(), skip + follow)]
    batches = list(itertools.islice(loader(skip), skip + follow))
    assert batches[:skip] == [None] * skip
    assert [b.tolist() for b in batches[skip:]] == straight[skip:]
