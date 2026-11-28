"""R4: the exact data skip, made fast (Maciej's decision of 2026-11-27).

documents/notes/ame_inference_plan.md, P0 step 15. A continuing run passes over the
batches it already trained on. The skip stays exact -- the same documents, tokens and
packer draws -- but runs on token lengths alone, which the Rust tokenizer counts on
all cores without building lists of ids. Three things are checked on the local data:

- the lengths are the lengths full tokenization gives;
- the stream, now tokenized by the dataset instead of an HF map, is the old one;
- the batches after a skip are the uninterrupted run's, through a real DataLoader,
  with 0 or 2 workers, at 1 or 4 ranks (world_size_independent), odd or even skips.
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


def dataset(tokenize_fn, monkeypatch, world_size=1, rank=0, independent=False):
    from src.core.datasets import C4Dataset

    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    monkeypatch.setenv("RANK", str(rank))
    return C4Dataset(
        sequence_length=SEQ,
        tokenize_fn=tokenize_fn,
        path=DATA,
        split="train",
        seed=123,
        use_new_sampling_method=True,
        shuffle=True,
        world_size_independent=independent,
    )


def test_the_lengths_are_full_tokenization_s(tokenize_fn, monkeypatch):
    texts = [
        doc["text"]
        for doc in itertools.islice(
            dataset(tokenize_fn, monkeypatch).raw_documents(), 300
        )
    ]
    full = [len(ids) for ids in tokenize_fn({"text": texts})["input_ids"]]
    assert tokenize_fn.lengths(texts) == full


def test_the_stream_is_the_old_hf_map_stream(tokenize_fn, monkeypatch):
    """The packer used to read an HF `map(tokenize_fn, batched=True)` of the same
    shuffled stream; tokenizing in the dataset must not move a single token."""
    data = dataset(tokenize_fn, monkeypatch)
    new = [list(s) for s in itertools.islice(iter(data), 400)]

    mapped = dataset(tokenize_fn, monkeypatch).raw_stream.map(tokenize_fn, batched=True)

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
