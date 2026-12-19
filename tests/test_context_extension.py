"""B1 of documents/notes/context_extension.md: AME's start at a longer context.

A checkpoint trained at one context, loaded weights-only into the same model built
for a longer one, keeps its slopes (a persistent buffer) until
`trainer.checkpoint.load.rebuild_slopes` rebuilds them for the new length, and
`far_tau_scale` multiplies tau on the far heads. Both happen right after the load
(main._extend_context_after_load), never on a continuation, and the same on
FSDP2's sharded tau as in one process.
"""

import math
import os
import traceback

import pytest
import torch
import torch.distributed as dist
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import checkpoint_fixtures as fx
import main as main_module
from src.core.ame import AMEAttention, extend_context, horizon_ladder
from src.core.checkpointing import load_checkpoint_from_file
from src.core.memory_parallel import MemoryParallelController
from src.core.model import parameter_groups

LONG = 64  # the checkpoint's context is fx.SEQ = 16
TAU0 = math.sqrt(64)  # h4: dmodel 256, 4 heads of 64
# The h4 ladders: 16 ... 4 x seq_len, geometric over 4 heads.
SHORT_HORIZONS = [16.0, 25.4, 40.3, 64.0]
LONG_HORIZONS = [16.0, 40.3, 101.6, 256.0]
THRESHOLD = 100.0  # heads 2 and 3 of the long ladder
SCALE = 1.5


def config_at(seq, overrides=()):
    """fx.h4_config's model at another sequence length."""
    with initialize_config_dir(
        version_base=None,
        config_dir=os.path.join(fx.REPO_ROOT, "configs", "_model", "h_balanced"),
    ):
        cfg = compose(
            config_name="h4",
            overrides=[
                f"common.sequence_length={seq}",
                f"common.vocab_size={fx.VOCAB}",
                "common.attention.type=ame",
                *overrides,
            ],
        )
    return OmegaConf.to_container(cfg, resolve=True)


def load_config(folder, **extend):
    return OmegaConf.create(
        {
            "type": "nano",
            "path": folder,
            "model_checkpoint_filename": fx.SAVE["model_checkpoint_filename"],
            "training_state_filename": None,
            "only_weights": True,
            **extend,
        }
    )


EXTEND = {
    "rebuild_slopes": True,
    "far_tau_scale": SCALE,
    "far_tau_min_horizon": THRESHOLD,
}


def fresh(config, mp_size=1, fsdp2_world=None):
    model = fx.build(config, seed=1)
    banks = MemoryParallelController(model, mp_size, compute_dtype=torch.float32)
    ignored = banks.ignored_parameters()
    if fsdp2_world is not None:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        mesh = init_device_mesh("cpu", (fsdp2_world,))
        for block in model.encoder.blocks:
            fully_shard(block, mesh=mesh, ignored_params=ignored)
        fully_shard(model, mesh=mesh, ignored_params=ignored)
    optimizer = torch.optim.AdamW(
        parameter_groups(model, 0.1, exclude=ignored, lr=fx.LR, bank_lr_ratio=1.0),
        lr=fx.LR,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    banks.build_optimizer(lr=fx.LR, weight_decay=0.0)
    return model, optimizer, scheduler


def ame_layers(model):
    return [m for m in model.modules() if isinstance(m, AMEAttention)]


def full(tensor):
    return (tensor.full_tensor() if hasattr(tensor, "full_tensor") else tensor).detach()


def state(model):
    """Every AME layer's slopes and tau, as full CPU tensors."""
    return [
        (full(layer.slopes).float().clone(), full(layer.tau).float().clone())
        for layer in ame_layers(model)
    ]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A trained h4 AME checkpoint at fx.SEQ, saved as the trainer saves (DCP)."""
    return fx.write_single_process(str(tmp_path_factory.mktemp("short")), legacy=False)


def load_long(checkpoint, **extend):
    os.environ["RANK"] = "0"
    model, optimizer, scheduler = fresh(config_at(LONG))
    load = load_config(checkpoint["folder"], **extend)
    load_checkpoint_from_file(load, model, optimizer, scheduler)
    return model, load


def ladder(seq):
    return horizon_ladder(4, TAU0, seq, 16.0, 4.0)


def test_the_ladders_are_the_ones_the_test_assumes():
    for seq, horizons in ((fx.SEQ, SHORT_HORIZONS), (LONG, LONG_HORIZONS)):
        got = (TAU0 / ladder(seq)).tolist()
        assert got == pytest.approx(horizons, abs=0.06)


def test_a_weights_only_load_brings_the_checkpoints_slopes_back(checkpoint):
    model, _ = load_long(checkpoint)
    for slopes, _ in state(model):
        assert torch.equal(slopes, ladder(fx.SEQ))


def test_rebuild_slopes_gives_the_ladder_of_this_runs_length(checkpoint):
    model, load = load_long(checkpoint, rebuild_slopes=True)
    _, tau_before = zip(*state(model))
    main_module._extend_context_after_load(load, model, None)
    for (slopes, tau), before in zip(state(model), tau_before):
        assert torch.equal(slopes, ladder(LONG))
        assert torch.equal(tau, before)  # far_tau_scale unset: tau untouched


def test_far_tau_scale_scales_exactly_the_far_heads(checkpoint):
    model, load = load_long(checkpoint, **EXTEND)
    _, tau_before = zip(*state(model))
    main_module._extend_context_after_load(load, model, None)
    far = torch.tensor([h >= THRESHOLD for h in LONG_HORIZONS])
    assert far.tolist() == [False, False, True, True]
    for (_, tau), before in zip(state(model), tau_before):
        expected = torch.where(far, before * SCALE, before)
        assert torch.equal(tau, expected)
        assert not torch.equal(tau, before)


def test_a_continuation_applies_neither(checkpoint):
    model, load = load_long(checkpoint, **EXTEND)
    before = state(model)
    main_module._extend_context_after_load(load, model, "a/continued/checkpoint")
    for (slopes, tau), (slopes0, tau0) in zip(state(model), before):
        assert torch.equal(slopes, slopes0) and torch.equal(tau, tau0)


def test_the_options_need_a_weights_only_start(checkpoint):
    model, load = load_long(checkpoint, **EXTEND)
    load.only_weights = False
    with pytest.raises(ValueError, match="weights-only start"):
        main_module._extend_context_after_load(load, model, None)


def test_without_the_options_nothing_happens(checkpoint):
    model, load = load_long(checkpoint)
    before = state(model)
    main_module._extend_context_after_load(load, model, None)
    for (slopes, tau), (slopes0, tau0) in zip(state(model), before):
        assert torch.equal(slopes, slopes0) and torch.equal(tau, tau0)


@pytest.mark.parametrize(
    "overrides, kwargs, match",
    [
        (["common.attention.type=gqa"], {"rebuild_slopes": True}, "has none"),
        (
            ["++common.attention.ame={slopes: [0.5, 0.25, 0.125, 0.0625]}"],
            {"rebuild_slopes": True},
            "has none to rebuild",
        ),
        (
            ["++common.attention.ame={learnable_slopes: true}"],
            {"rebuild_slopes": True},
            "has none to rebuild",
        ),
        ([], {"far_tau_scale": 2.0}, "needs far_tau_min_horizon"),
        ([], {"far_tau_scale": 0.0, "far_tau_min_horizon": 10}, "positive"),
    ],
)
def test_extend_context_refuses_what_it_cannot_do(overrides, kwargs, match):
    model = fx.build(config_at(LONG, overrides))
    with pytest.raises(ValueError, match=match):
        extend_context(model, **kwargs)


def test_the_report_reads_the_new_horizons(checkpoint):
    model, _ = load_long(checkpoint)
    report = extend_context(model, **EXTEND)
    assert [row["layer"] for row in report] == list(range(len(ame_layers(model))))
    for row, layer in zip(report, ame_layers(model)):
        assert row["horizons"] == pytest.approx(layer.horizons().tolist(), abs=0.1)


def fsdp2_worker(rank, world_size, port, folder, out):
    try:
        os.environ.update(
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port),
            RANK=str(rank),
            WORLD_SIZE=str(world_size),
            LOCAL_RANK=str(rank),
        )
        dist.init_process_group("gloo", rank=rank, world_size=world_size)
        model, optimizer, scheduler = fresh(
            config_at(LONG), mp_size=world_size, fsdp2_world=world_size
        )
        load = load_config(folder, **EXTEND)
        load_checkpoint_from_file(load, model, optimizer, scheduler)
        # tau is sharded over the ranks: the case the helper must handle.
        assert hasattr(ame_layers(model)[0].tau, "device_mesh")
        main_module._extend_context_after_load(load, model, None)
        result = state(model)
        dist.barrier()
        if rank == 0:
            torch.save({"status": "ok", "state": result}, out)
    except Exception:  # noqa: BLE001
        if rank == 0 or not os.path.exists(out):
            torch.save({"status": "error", "message": traceback.format_exc()}, out)
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_fsdp2_scales_the_sharded_tau_as_one_process_does(checkpoint, tmp_path):
    from conftest import spawn_on_free_port

    out = str(tmp_path / "out.pt")
    spawn_on_free_port(
        fsdp2_worker, lambda port: (2, port, checkpoint["folder"], out), 2
    )
    result = torch.load(out, weights_only=False)
    if result["status"] != "ok":
        pytest.fail(result["message"])
    model, load = load_long(checkpoint, **EXTEND)
    main_module._extend_context_after_load(load, model, None)
    for (slopes, tau), (slopes1, tau1) in zip(result["state"], state(model)):
        assert torch.equal(slopes, slopes1)
        assert torch.equal(tau, tau1)


# ---------------------------------------------------------------------------
# B2: dense RoPE scaling, `rope_scaling` beside `rope_base`.

from src.core.model import RoPE, RoPEAttention  # noqa: E402

ROPE_KEY = "model.encoder.block_fn.attention_fn"


def rope_layers(model):
    return [m.rope for m in model.modules() if isinstance(m, RoPEAttention)]


def dense_at(seq, scaling=None, extra=()):
    overrides = ["common.attention.type=gqa", *extra]
    if scaling is not None:
        overrides.append(f"+{ROPE_KEY}.rope_scaling={scaling}")
    return fx.build(config_at(seq, overrides))


def old_rope(length, scale_freqs):
    """RoPE as RoPEAttention built it before rope_scaling existed."""
    return RoPE(
        dhead=64,
        length=length,
        base=10000,
        apply_freq_scaling=scale_freqs,
        factor=32,
        low_freq_factor=1,
        high_freq_factor=4,
        original_max_position_embeddings=8192,
    )


def test_b2_rope_scaling_null_gives_todays_tables_bit_for_bit():
    for rope in rope_layers(dense_at(LONG)):
        reference = old_rope(LONG, scale_freqs=False)
        assert torch.equal(rope.sin, reference.sin)
        assert torch.equal(rope.cos, reference.cos)


def test_b2_llama3_with_the_old_numbers_is_rope_scale_freqs():
    scaled = dense_at(
        LONG,
        "{type: llama3, factor: 32, original_max_position_embeddings: 8192, "
        "low_freq_factor: 1, high_freq_factor: 4}",
    )
    legacy = dense_at(LONG, extra=[f"{ROPE_KEY}.rope_scale_freqs=true"])
    for rope, reference in zip(rope_layers(scaled), rope_layers(legacy)):
        assert torch.equal(rope.sin, reference.sin)
        assert torch.equal(rope.cos, reference.cos)
    assert not torch.equal(
        rope_layers(scaled)[0].sin, old_rope(LONG, scale_freqs=False).sin
    )


def test_b2_linear_puts_position_s_times_p_where_p_was():
    s = 4
    stretched = rope_layers(dense_at(LONG, f"{{type: linear, factor: {s}}}"))[0]
    plain = old_rope(LONG, scale_freqs=False)
    positions = torch.arange(0, LONG // s)
    assert torch.allclose(stretched.sin[positions * s], plain.sin[positions], atol=1e-5)
    assert torch.allclose(stretched.cos[positions * s], plain.cos[positions], atol=1e-5)


def test_b2_llama3_keeps_the_fast_frequencies_and_divides_the_slow():
    """Built for 2k -> 8k: wavelengths under 512 kept, over 2048 divided by 4."""
    rope = rope_layers(
        dense_at(
            LONG,
            "{type: llama3, factor: 4, original_max_position_embeddings: 2048, "
            "low_freq_factor: 1, high_freq_factor: 4}",
        )
    )[0]
    plain = old_rope(LONG, scale_freqs=False)
    angle = torch.atan2(rope.sin[1], rope.cos[1])[:32].double()
    base = torch.atan2(plain.sin[1], plain.cos[1])[:32].double()
    wavelength = 2 * math.pi / base
    fast, slow = wavelength < 512, wavelength > 2048
    assert fast.any() and slow.any()
    assert torch.allclose(angle[fast], base[fast], atol=1e-6)
    assert torch.allclose(angle[slow], base[slow] / 4, atol=1e-6)


def test_b2_a_longer_dense_model_loads_a_shorter_ones_weights_strictly():
    short = dense_at(fx.SEQ)
    long = dense_at(LONG, "{type: linear, factor: 4}")
    long.load_state_dict(short.state_dict(), strict=True)


@pytest.mark.parametrize(
    "scaling, extra, match",
    [
        (
            "{type: linear, factor: 4}",
            [f"{ROPE_KEY}.rope_scale_freqs=true"],
            "not both",
        ),
        ("{type: yarn, factor: 4}", [], "type must be one of"),
        ("{type: linear}", [], "takes exactly"),
        ("{type: linear, factor: 4, low_freq_factor: 1}", [], "takes exactly"),
        ("{type: linear, factor: 0}", [], "positive"),
        (
            "{type: linear, factor: 4}",
            ["++common.attention.gqa={rope: false}"],
            "needs the rotary",
        ),
    ],
)
def test_b2_rope_scaling_refuses_what_it_cannot_do(scaling, extra, match):
    with pytest.raises(Exception, match=match):
        dense_at(LONG, scaling, extra)


def test_b2_ame_ignores_rope_scaling_as_it_ignores_rope_base():
    plain = fx.build(config_at(LONG))
    scaled = fx.build(
        config_at(LONG, [f"+{ROPE_KEY}.rope_scaling={{type: linear, factor: 4}}"])
    )
    for a, b in zip(plain.state_dict().values(), scaled.state_dict().values()):
        assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# B4: `long_rows` and `split_rows` in FineWebEduDataset, the five invariants of
# context_extension.md, "Data: the long rows". The corpus and the stub tokenizer
# are tests/test_data_order.py's: each word is its own token id, below 5000.

import hashlib  # noqa: E402
import random  # noqa: E402

import numpy as np  # noqa: E402
from datasets import Dataset  # noqa: E402

from src.core.datasets import FineWebEduDataset, get_dataloader  # noqa: E402

D_SEQ = 8
D_BATCH = 16
D_STEPS = 6
MARK = 10000  # long window i is [MARK + i] * length: no packed token reaches it
PATTERN = [True, True, False]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    rng = random.Random(0)
    texts = [
        " ".join(str(rng.randrange(1, 5000)) for _ in range(rng.randint(3, 40)))
        for _ in range(256)
    ]
    path = tmp_path_factory.mktemp("corpus") / "fineweb"
    Dataset.from_dict({"text": texts}).save_to_disk(str(path))
    return str(path)


def stub_tokenize_fn():
    def tokenize(examples):
        return {
            "input_ids": [
                [int(word) for word in text.split()] + [0] for text in examples["text"]
            ]
        }

    return tokenize


def windows_file(folder, length, count):
    rows = (MARK + np.arange(count, dtype=np.uint16))[:, None].repeat(length, axis=1)
    path = os.path.join(str(folder), f"long_train_{length}.u16")
    rows.astype(np.uint16).tofile(path)
    return path


def dataset(corpus, seq=D_SEQ, long_path=None, split_rows=None):
    return FineWebEduDataset(
        sequence_length=seq,
        tokenize_fn=stub_tokenize_fn(),
        path=corpus,
        seed=124,
        shuffle=True,
        world_size_independent=True,
        holdout="train",
        holdout_rows=16,
        long_rows=(
            None if long_path is None else {"path": long_path, "pattern": PATTERN}
        ),
        split_rows=split_rows,
    )


def steps_of(make, monkeypatch, world_size, batch=D_BATCH, steps=D_STEPS, workers=2):
    """Each step's rows, gathered over the ranks in rank order."""
    out = [[] for _ in range(steps)]
    for rank in range(world_size):
        monkeypatch.setenv("WORLD_SIZE", str(world_size))
        monkeypatch.setenv("RANK", str(rank))
        loader = get_dataloader(make(), total_batch_size=batch, num_workers=workers)
        for step, rows in zip(range(steps), loader):
            out[step].extend(tuple(row.tolist()) for row in rows)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    return out


def is_long(row):
    return row[0] >= MARK


def test_b4_no_long_window_is_used_twice(corpus, tmp_path, monkeypatch):
    path = windows_file(tmp_path, D_SEQ, 200)
    steps = steps_of(lambda: dataset(corpus, long_path=path), monkeypatch, 1)
    used = [row[0] - MARK for step in steps for row in step if is_long(row)]
    assert len(used) > 0 and len(used) == len(set(used))
    for step in steps:
        for row in step:
            if is_long(row):
                assert set(row) == {row[0]}  # a whole window, not a mix


@pytest.mark.parametrize("world_size", [2, 4])
def test_b4_a_step_has_the_same_rows_at_any_gpu_count(
    corpus, tmp_path, monkeypatch, world_size
):
    path = windows_file(tmp_path, D_SEQ, 200)
    make = lambda: dataset(corpus, long_path=path)  # noqa: E731
    one = steps_of(make, monkeypatch, 1)
    many = steps_of(make, monkeypatch, world_size)
    for single, split in zip(one, many):
        assert sorted(split) == sorted(single)


def test_b4_every_step_has_two_thirds_long_rows(corpus, tmp_path, monkeypatch):
    path = windows_file(tmp_path, D_SEQ, 200)
    steps = steps_of(lambda: dataset(corpus, long_path=path), monkeypatch, 1)
    for step in steps:
        assert len(step) == D_BATCH
        assert abs(sum(map(is_long, step)) - D_BATCH * 2 / 3) <= 1


def test_b4_split_rows_gives_the_long_streams_tokens_in_order(
    corpus, tmp_path, monkeypatch
):
    k = 4
    long_seq = k * (D_SEQ - 1) + 1
    path = windows_file(tmp_path, long_seq, 200)
    long_steps = steps_of(
        lambda: dataset(corpus, seq=long_seq, long_path=path), monkeypatch, 1
    )
    short_steps = steps_of(
        lambda: dataset(corpus, long_path=path, split_rows=k),
        monkeypatch,
        1,
        batch=D_BATCH * k,
    )
    for long_rows, short_rows in zip(long_steps, short_steps):
        assert len(short_rows) == k * len(long_rows)
        for i, row in enumerate(long_rows):
            pieces = short_rows[k * i : k * (i + 1)]
            assert all(len(piece) == D_SEQ for piece in pieces)
            rebuilt = list(pieces[0]) + [t for p in pieces[1:] for t in p[1:]]
            assert rebuilt == list(row)


def test_b4_split_rows_alone_cuts_the_packed_rows(corpus, monkeypatch):
    k = 2
    long_steps = steps_of(
        lambda: dataset(corpus, seq=k * (D_SEQ - 1) + 1), monkeypatch, 1
    )
    short_steps = steps_of(
        lambda: dataset(corpus, split_rows=k), monkeypatch, 1, batch=D_BATCH * k
    )
    for long_rows, short_rows in zip(long_steps, short_steps):
        for i, row in enumerate(long_rows):
            a, b = short_rows[k * i : k * (i + 1)]
            assert list(a) + list(b[1:]) == list(row)


# sha256 of the first D_STEPS steps of today's stream (seed 124, 2 workers, 1 GPU)
# on the corpus above, computed with ame_main's src/core/datasets.py before
# long_rows and split_rows existed (2026-12-19).
TODAYS_STREAM_SHA256 = (
    "d082883e9a333f43a35c9b5fadb91bb007b9327097573d84de45dc4fcfd3ba36"
)


def stream_digest(steps):
    digest = hashlib.sha256()
    for step in steps:
        digest.update(np.asarray(step, dtype=np.int64).tobytes())
    return digest.hexdigest()


def test_b4_with_neither_option_the_stream_is_todays(corpus, monkeypatch):
    steps = steps_of(lambda: dataset(corpus), monkeypatch, 1)
    assert stream_digest(steps) == TODAYS_STREAM_SHA256


def test_b4_running_out_of_windows_is_an_error(corpus, tmp_path, monkeypatch):
    path = windows_file(tmp_path, D_SEQ, 4)
    with pytest.raises(Exception, match="has used every one"):
        steps_of(lambda: dataset(corpus, long_path=path), monkeypatch, 1, workers=0)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"split_rows": 1}, "integer >= 2"),
        ({"long_rows": {"path": "x"}}, "takes {path, pattern}"),
        ({"long_rows": {"path": "x", "pattern": [False]}}, "at least one true"),
        ({"split_rows": 2, "max_samples": 4}, "not for a capped eval set"),
    ],
)
def test_b4_the_options_refuse_what_they_cannot_do(corpus, kwargs, match):
    with pytest.raises(ValueError, match=match):
        FineWebEduDataset(
            sequence_length=D_SEQ,
            tokenize_fn=stub_tokenize_fn(),
            path=corpus,
            seed=124,
            world_size_independent=True,
            holdout="train",
            holdout_rows=16,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# B3: scripts/build_long_docs.py, on a small corpus with the stub tokenizer.

import json  # noqa: E402


def load_script(name):
    """A script as an importable module, so a pool can pickle its functions."""
    import importlib
    import sys

    scripts = os.path.join(fx.REPO_ROOT, "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    return importlib.import_module(name)


B3_T = 32
B3_ROWS_PER_SEGMENT = 40


@pytest.fixture(scope="module")
def long_corpus(tmp_path_factory):
    """64 segments of 40 documents; every third document 40-120 words long."""
    rng = random.Random(1)
    texts = []
    for i in range(64 * B3_ROWS_PER_SEGMENT):
        words = rng.randint(40, 120) if i % 3 == 0 else rng.randint(3, 20)
        texts.append(" ".join(str(rng.randrange(1, 5000)) for _ in range(words)))
    path = tmp_path_factory.mktemp("long_corpus") / "fineweb"
    Dataset.from_dict({"text": texts}).save_to_disk(str(path))
    return str(path), texts


def stub_tokenize_with_lengths():
    tokenize = stub_tokenize_fn()
    tokenize.lengths = lambda texts: [len(t.split()) + 1 for t in texts]
    return tokenize


def build(monkeypatch, corpus_path, out):
    import src.core.datasets as datasets_module

    monkeypatch.setattr(
        datasets_module, "gpt_neox_tokenize_fn", stub_tokenize_with_lengths
    )
    builder = load_script("build_long_docs")
    builder.main(
        [
            "--data",
            corpus_path,
            "--out",
            str(out),
            "--length",
            str(B3_T),
            "--needed",
            "60",
            "--chunk",
            "10",
            "--workers",
            "2",
            "--holdout-rows",
            "256",
        ]
    )
    return builder


def read_windows(out, name):
    meta = json.load(open(os.path.join(out, f"{name}_{B3_T}.json")))
    array = np.fromfile(os.path.join(out, f"{name}_{B3_T}.u16"), dtype=np.uint16)
    return array.reshape(meta["shape"]), meta


def test_b3_segment_bounds_are_the_trainers_cut(long_corpus):
    builder = load_script("build_long_docs")
    path, texts = long_corpus
    full = Dataset.from_dict({"text": texts})
    bounds = builder.segment_bounds(len(full), holdout_rows=256)
    for index, (start, cut, end) in enumerate(bounds):
        shard = full.shard(64, index, contiguous=True)
        assert shard["text"] == texts[start:end]
        assert cut == end - 4
    for kind, rows in (
        ("train", [r for s, c, e in bounds for r in range(s, c)]),
        ("eval", [r for s, c, e in bounds for r in range(c, e)]),
    ):
        split = FineWebEduDataset(
            sequence_length=8,
            tokenize_fn=stub_tokenize_fn(),
            path=path,
            seed=0,
            shuffle=False,
            world_size_independent=True,
            holdout=kind,
            holdout_rows=256,
        )
        held = sorted(doc["text"] for doc in split.raw_stream)
        assert held == sorted(texts[r] for r in rows)


def test_b3_windows_come_from_where_the_plan_says(long_corpus, tmp_path, monkeypatch):
    path, texts = long_corpus
    builder = build(monkeypatch, path, tmp_path / "a")
    bounds = builder.segment_bounds(len(texts), holdout_rows=256)
    ids = [[int(w) for w in t.split()] + [0] for t in texts]

    train, meta = read_windows(tmp_path / "a", "long_train")
    assert train.shape[1] == B3_T and len(train) >= 66  # 110% of 60
    middle_rows = {
        r
        for s, c, e in bounds
        for r in range(s + (c - s) // 2, c)
        if len(ids[r]) >= B3_T
    }
    sources = []
    for window in train.tolist():
        matches = [
            r
            for r in middle_rows
            if any(
                ids[r][o : o + B3_T] == window for o in range(len(ids[r]) - B3_T + 1)
            )
        ]
        assert matches, "a train window from outside the second half of the train rows"
        sources.append(matches[0])
    assert len(set(sources)) == len(sources)  # one window per document

    evals, eval_meta = read_windows(tmp_path / "a", "long_eval")
    rows = np.load(os.path.join(tmp_path / "a", f"long_eval_{B3_T}.rows.npy"))
    eval_rows = [r for s, c, e in bounds for r in range(c, e) if len(ids[r]) >= B3_T]
    assert sorted(rows.tolist()) == eval_rows
    for row, window in zip(rows.tolist(), evals.tolist()):
        assert window == ids[row][:B3_T]
    assert eval_meta["census"]["documents"] == 256
    assert (
        eval_meta["census"]["documents_of_T_tokens_dropped_by_the_character_filter"]
        == 0
    )


def test_b3_the_build_is_deterministic(long_corpus, tmp_path, monkeypatch):
    path, _ = long_corpus
    build(monkeypatch, path, tmp_path / "a")
    build(monkeypatch, path, tmp_path / "b")
    for name in ("long_train", "long_eval"):
        a, _ = read_windows(tmp_path / "a", name)
        b, _ = read_windows(tmp_path / "b", name)
        assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# B5: scripts/eval_context.py and src/core/long_context.py, on tiny exports: an
# h4 model "trained" at fx.SEQ, with an eval loader on a small corpus whose words
# are token ids below fx.VOCAB.

from src.core import export as ex  # noqa: E402
from src.core import long_context as lc  # noqa: E402


@pytest.fixture(scope="module")
def small_corpus(tmp_path_factory):
    rng = random.Random(2)
    texts = [
        " ".join(str(rng.randrange(1, fx.VOCAB)) for _ in range(rng.randint(3, 40)))
        for _ in range(512)
    ]
    path = tmp_path_factory.mktemp("small_corpus") / "fineweb"
    Dataset.from_dict({"text": texts}).save_to_disk(str(path))
    return str(path)


def run_config(attention, corpus, seq=fx.SEQ):
    """A resolved run config: the h4 model, and the trainer keys holdout_ce reads."""
    config = config_at(seq, [f"common.attention.type={attention}"])
    config["trainer"] = {
        "gradient_accumulation_steps": 2,
        "n_eval_steps": 1,
        "eval_dataloader": {
            "_target_": "src.core.datasets.get_dataloader",
            "dataset": {
                "_target_": "src.core.datasets.FineWebEduDataset",
                "holdout": "eval",
                "holdout_rows": 128,
                "max_samples": 32,
                "path": corpus,
                "seed": 123,
                "sequence_length": seq,
                "shuffle": False,
                "tokenize_fn": {"_target_": "test_context_extension.stub_tokenize_fn"},
                "use_new_sampling_method": True,
                "world_size_independent": True,
            },
            "num_workers": 0,
            "total_batch_size": 8,
        },
    }
    return config


@pytest.fixture(scope="module")
def tiny_exports(small_corpus, tmp_path_factory):
    root = tmp_path_factory.mktemp("exports")
    folders = {}
    for attention in ("ame", "gqa"):
        config = run_config(attention, small_corpus)
        torch.manual_seed(0)
        model = ex.plain_model(config, "cpu")
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(0.02 * torch.randn_like(parameter))
        meta = ex.make_meta(
            config=config,
            created_by="test",
            step=9,
            n_steps=10,
            processed_tokens=0,
            final=True,
            final_ce=None,
            wandb={"run_id": f"tiny_{attention}"},
            code_commit=None,
            numerics=ex.training_numerics(config, world_size=1, cuda=False),
        )
        folders[attention] = ex.write_export(
            str(root / attention), model.state_dict(), config, meta
        )
    return folders


def brute_masks(x, short, scored):
    """copy_masks by its definition, one target at a time."""
    n = len(x) - 1
    far, near = [], []
    for t in range(n - scored + 1, n + 1):
        ends = [j for j in range(1, t) if (x[j - 1], x[j]) == (x[t - 1], x[t])]
        is_near = any(j >= n - short + 1 for j in ends)
        near.append(is_near)
        far.append(any(j <= n - short for j in ends) and not is_near)
    return np.array(far), np.array(near)


@pytest.mark.parametrize(
    "x, far, near",
    [
        # n = 12, short 4, 3 scored: targets 10-12; the short pass sees the pairs
        # ending at j >= 9. (7, 8) ends at j = 2 only: far. (8, 9) nowhere earlier.
        # (9, 7) ends at j = 9: near.
        (
            [100, 7, 8, 104, 7, 101, 102, 103, 9, 7, 8, 9, 7],
            [True, False, False],
            [False, False, True],
        ),
        # The edges: (5, 6) ends at j = 8 = n - short, still far; (6, 5) at j = 9,
        # the first the short pass sees: near.
        (
            [100, 101, 102, 103, 104, 105, 106, 5, 6, 5, 6, 5, 107],
            [True, False, False],
            [False, True, False],
        ),
    ],
)
def test_b5_copy_masks_on_hand_made_sequences(x, far, near):
    got_far, got_near = lc.copy_masks(x, short=4, scored=3)
    assert got_far.tolist() == far
    assert got_near.tolist() == near
    brute_far, brute_near = brute_masks(x, 4, 3)
    assert brute_far.tolist() == far and brute_near.tolist() == near


def test_b5_copy_masks_match_their_definition_on_random_windows():
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.integers(0, 6, size=97)  # few ids: many repeated pairs
        far, near = lc.copy_masks(x, short=32, scored=16)
        brute_far, brute_near = brute_masks(x.tolist(), 32, 16)
        assert np.array_equal(far, brute_far) and np.array_equal(near, brute_near)
        assert not (far & near).any()


def b5_main(argv):
    return load_script("eval_context").main([*argv, "--device", "cpu"])


HOLDOUT_TINY = [
    "--holdout-sequence-length",
    str(fx.SEQ),
    "--holdout-samples",
    "32",
    "--holdout-batch",
    "8",
]


@pytest.mark.parametrize("attention", ["ame", "gqa"])
def test_b5_holdout2k_with_trained_slopes_equals_eval_holdout(
    tiny_exports, tmp_path, attention
):
    folder = tiny_exports[attention]
    load_script("eval_holdout").main(
        ["--export", folder, "--device", "cpu", "--out", str(tmp_path / "ref.json")]
    )
    reference = json.load(open(tmp_path / "ref.json"))
    b5_main(["--export", folder, "--out", str(tmp_path), "--holdout2k", *HOLDOUT_TINY])
    family = "ame" if attention == "ame" else "dense"
    tag = f"L{fx.SEQ}.slopes-trained" if family == "ame" else f"L{fx.SEQ}.rope-asis"
    record = json.load(open(tmp_path / f"tiny_{attention}" / f"{tag}.json"))
    assert record["family"] == family
    got = record["holdout2k"]
    assert got["samples"] == reference["samples"] == 32
    assert abs(got["holdout_ce"] - reference["holdout_ce"]) < 1e-6
    assert abs(got["final_ce_as_logged"] - reference["final_ce_as_logged"]) < 1e-6
    rows = np.load(tmp_path / f"tiny_{attention}" / f"{tag}.holdout2k.npz")["rows"]
    assert len(rows) == got["rows"] == 32
    assert abs(rows.mean() - reference["holdout_ce"]) < 1e-6


@pytest.mark.parametrize("attention", ["ame", "gqa"])
def test_b5_a_longer_build_scores_short_rows_as_the_trained_one(
    tiny_exports, attention
):
    """Built for 4x the length, with nothing else changed, a model scores rows of
    its trained length as before: the slopes stay, RoPE's first rows are the same."""
    folder = tiny_exports[attention]
    own = lc.load_at_length(folder)
    long = lc.load_at_length(folder, 4 * fx.SEQ)
    assert long.sequence_length == 4 * fx.SEQ and long.trained_length == fx.SEQ
    a = lc.holdout_2k(own.loaded, None, fx.SEQ, 32, 8)
    b = lc.holdout_2k(long.loaded, None, fx.SEQ, 32, 8)
    assert abs(a["holdout_ce"] - b["holdout_ce"]) < 1e-6


B5_LENGTH = 513  # n = 512 inputs: position bins [0, 256) and [256, 512)
B5_SHORT = 64
B5_SCORED = 32


def long_windows(folder, count=3, length=B5_LENGTH):
    """Windows over few ids, so that pairs repeat near and far."""
    rng = np.random.default_rng(3)
    windows = rng.integers(1, 30, size=(count, length)).astype(np.uint16)
    path = os.path.join(str(folder), f"long_eval_{length}.u16")
    windows.tofile(path)
    np.save(path[: -len(".u16")] + ".rows.npy", np.arange(count) * 7)
    return path, windows.astype(np.int64)


@pytest.mark.parametrize("attention", ["ame", "gqa"])
def test_b5_the_long_measures_are_what_the_plan_defines(
    tiny_exports, tmp_path, attention
):
    folder = tiny_exports[attention]
    path, windows = long_windows(tmp_path)
    b5_main(
        [
            "--export",
            folder,
            "--out",
            str(tmp_path),
            "--sequence-length",
            str(B5_LENGTH),
            "--data",
            path,
            "--short",
            str(B5_SHORT),
            "--scored",
            str(B5_SCORED),
            "--batch-size",
            "2",
        ]
    )
    family = "ame" if attention == "ame" else "dense"
    tag = (
        f"L{B5_LENGTH}.slopes-trained" if family == "ame" else f"L{B5_LENGTH}.rope-asis"
    )
    run = tmp_path / f"tiny_{attention}"
    record = json.load(open(run / f"{tag}.json"))
    arrays = np.load(run / f"{tag}.npz")

    # Each target's loss, from its own forward: the full window, and the last
    # B5_SHORT inputs only.
    at = lc.load_at_length(folder, B5_LENGTH)
    n = B5_LENGTH - 1
    tokens = torch.from_numpy(windows)
    with torch.no_grad():
        logits_full = at.loaded.model(tokens[:, :n])
        logits_short = at.loaded.model(tokens[:, n - B5_SHORT : n])
    for w in range(len(windows)):
        for k, t in enumerate(range(n - B5_SCORED + 1, n + 1)):
            target = tokens[w, t]
            full = torch.nn.functional.cross_entropy(logits_full[w, t - 1], target)
            short = torch.nn.functional.cross_entropy(
                logits_short[w, t - 1 - (n - B5_SHORT)], target
            )
            assert abs(arrays["full"][w, k] - full.item()) < 1e-5
            assert abs(arrays[f"short_{B5_SHORT}"][w, k] - short.item()) < 1e-5
        far, near = brute_masks(windows[w].tolist(), B5_SHORT, B5_SCORED)
        assert np.array_equal(arrays[f"far_{B5_SHORT}"][w], far)
        assert np.array_equal(arrays[f"near_{B5_SHORT}"][w], near)
    assert arrays["rows"].tolist() == [0, 7, 14]

    long = record["long"]
    full, short = arrays["full"].astype(float), arrays[f"short_{B5_SHORT}"].astype(
        float
    )
    far = arrays[f"far_{B5_SHORT}"]
    assert far.any() and arrays[f"near_{B5_SHORT}"].any()
    assert abs(long["loss"] - full.mean()) < 1e-9
    measures = long["short"][str(B5_SHORT)]
    assert abs(measures["gain"] - (short - full).mean()) < 1e-9
    assert abs(measures["far_copies"]["gain"] - (short - full)[far].mean()) < 1e-9
    assert measures["far_copies"]["targets"] == int(far.sum())
    every = torch.nn.functional.cross_entropy(
        logits_full.flatten(0, 1), tokens[:, 1:].flatten(), reduction="none"
    ).view(len(windows), n)
    assert [(b["from"], b["to"]) for b in long["loss_by_position"]] == [
        (0, 256),
        (256, 512),
    ]
    for b in long["loss_by_position"]:
        expected = every[:, b["from"] : b["to"]].mean().item()
        assert abs(b["loss"] - expected) < 1e-5


def test_b5_the_settings_reach_the_model(tiny_exports):
    ame = lc.load_at_length(
        tiny_exports["ame"],
        LONG,
        lc.Setting(slopes="rebuilt", tau_scale=SCALE, tau_min_horizon=THRESHOLD),
    )
    assert ame.tag == f"L{LONG}.slopes-rebuilt.tau1.5-h100"
    trained = lc.load_at_length(tiny_exports["ame"], LONG)
    factors = torch.tensor([SCALE if h >= THRESHOLD else 1.0 for h in LONG_HORIZONS])
    for layer, before in zip(
        ame_layers(ame.loaded.model), ame_layers(trained.loaded.model)
    ):
        assert torch.equal(layer.tau, before.tau * factors)
        assert torch.allclose(layer.slopes, ladder(LONG).to(layer.slopes.dtype))
        assert torch.equal(before.slopes, ladder(fx.SEQ).to(before.slopes.dtype))
    assert len(ame.layers) == 4 and len(ame.layers[0]["tau"]) == 4

    dense = lc.load_at_length(
        tiny_exports["gqa"],
        LONG,
        lc.Setting(rope_scaling={"type": "linear", "factor": 4}),
    )
    assert dense.tag == f"L{LONG}.rope-linearx4"
    assert dense.layers["linear_factor"] == 4 and dense.layers["length"] == LONG
    abf = lc.load_at_length(tiny_exports["gqa"], LONG, lc.Setting(rope_base=500000))
    assert abf.tag == f"L{LONG}.base500000" and abf.layers["base"] == 500000

    with pytest.raises(ValueError, match="no RoPE"):
        lc.load_at_length(tiny_exports["ame"], LONG, lc.Setting(rope_base=500000))
    with pytest.raises(ValueError, match="no AME layers"):
        lc.load_at_length(tiny_exports["gqa"], LONG, lc.Setting(slopes="rebuilt"))
    with pytest.raises(ValueError, match="tau_min_horizon"):
        lc.Setting(tau_scale=1.5)


def test_b5_a_record_refuses_another_model_under_its_tag(tmp_path):
    path = str(tmp_path / "r" / "tag.json")
    lc.merge_record(path, {"export": "/a", "tag": "t"}, "long", {"loss": 1.0})
    lc.merge_record(path, {"export": "/a", "tag": "t"}, "holdout2k", {"x": 2})
    record = json.load(open(path))
    assert record["long"] == {"loss": 1.0} and record["holdout2k"] == {"x": 2}
    with pytest.raises(ValueError, match="another model"):
        lc.merge_record(path, {"export": "/b", "tag": "t"}, "long", {"loss": 3.0})


# ---------------------------------------------------------------------------
# B6: scripts/eval_probes.py. The cue pool is ids 40-95 (counted 20,000 times);
# the filler windows use ids 1-29, so every pool id is free in every window.


class CharTokenizer:
    """One token per character of the probe texts, ids 1-95 as the tiny vocab."""

    def __init__(self):
        from string import digits

        import eval_probes as probes

        text = probes.passkey_text(200, 0.5, 12345)
        alphabet = sorted(set(text + digits))
        assert len(alphabet) < fx.VOCAB
        self.ids = {c: i + 1 for i, c in enumerate(alphabet)}
        self.chars = {i: c for c, i in self.ids.items()}

    def encode(self, text, add_special_tokens=False):
        return [self.ids[c] for c in text]

    def decode(self, ids):
        return "".join(self.chars.get(int(i), "") for i in ids)


def probes_module():
    return load_script("eval_probes")


@pytest.fixture(scope="module")
def pool_file(tmp_path_factory):
    counts = torch.full((fx.VOCAB,), 100, dtype=torch.long)
    counts[40:] = 20000
    path = tmp_path_factory.mktemp("pool") / "token_counts.pt"
    torch.save({"occurrences": counts, "steps_seen": counts, "steps": 1}, path)
    return str(path)


def test_b6_the_cue_pool_is_the_frequent_ids_but_end_of_text(pool_file, tmp_path):
    probes = probes_module()
    assert probes.cue_pool(pool_file).tolist() == list(range(40, fx.VOCAB))
    counts = torch.full((fx.VOCAB,), 20000, dtype=torch.long)
    torch.save({"occurrences": counts}, tmp_path / "all.pt")
    assert 0 not in probes.cue_pool(str(tmp_path / "all.pt")).tolist()


def b6_windows(count=4, length=B5_LENGTH):
    return np.random.default_rng(5).integers(1, 30, size=(count, length))


@pytest.mark.parametrize("probe", ["P1", "P2a", "P2b"])
def test_b6_samples_are_identical_for_one_seed(pool_file, probe):
    probes = probes_module()
    pool = probes.cue_pool(pool_file)
    window = b6_windows()[0]

    def make(seed):
        rng = probes.rng_for(seed, probe, 256, 3)
        if probe == "P1":
            return probes.p1_sample(window, pool, 256, rng)[0]
        return probes.p2_sample(window, pool, 256, rng, probe == "P2b")[0]

    assert np.array_equal(make(0), make(0))
    assert not np.array_equal(make(0), make(1))
    assert np.array_equal(
        probes.window_order(0, probe, 50, 10), probes.window_order(0, probe, 50, 10)
    )


@pytest.mark.parametrize("d", [32, 100, 256, 448])
def test_b6_p1_plants_every_cue_once_and_repeats_it_at_the_end(pool_file, d):
    probes = probes_module()
    pool = probes.cue_pool(pool_file)
    window = b6_windows()[1]
    x, cue = probes.p1_sample(window, pool, d, probes.rng_for(0, "P1", d, 0))
    n = len(x) - 1
    assert len(set(cue.tolist())) == 32 and not np.isin(cue, window).any()
    assert x[n - d - 31 : n - d + 1].tolist() == cue.tolist()  # ends d before x_n
    assert x[n - 31 :].tolist() == cue.tolist()
    for token in cue:
        assert (x == token).sum() == 2
    untouched = np.ones(len(x), bool)
    untouched[n - d - 31 : n - d + 1] = False
    untouched[n - 31 :] = False
    assert np.array_equal(x[untouched], window[untouched])


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("d", [3, 256, 500])
def test_b6_p2_keys_are_unique_and_the_answer_sits_d_before(pool_file, shared, d):
    probes = probes_module()
    pool = probes.cue_pool(pool_file)
    window = b6_windows()[2]
    rng = probes.rng_for(0, "P2b" if shared else "P2a", d, 0)
    x, keys, values, j = probes.p2_sample(window, pool, d, rng, shared)
    n = len(x) - 1
    width = 3 if shared else 2
    assert (
        x[n] == values[j] and x[n - d] == values[j] and x[n - d - width + 1] == keys[j]
    )
    assert x[n - width + 1] == keys[j]
    for i in range(16):
        expected = 2 if i == j else 1
        assert (x == keys[i]).sum() == expected and (x == values[i]).sum() == expected
        (p,) = np.nonzero(x[: n - width + 1] == keys[i])[0][:1]
        assert x[p + width - 1] == values[i]
    if shared:
        b = x[n - 1]
        assert (x == b).sum() == 17 and b not in keys and b not in values
    cues = np.concatenate([keys, values])
    assert not np.isin(cues, window).any()


def test_b6_p3_fits_its_context_and_puts_the_key_at_its_depth():
    probes = probes_module()
    tokenizer = CharTokenizer()
    for depth in (0.1, 0.5, 0.9):
        n_filler = probes.filler_chars(tokenizer, 400, depth)
        prompt, key, answer = probes.p3_sample(
            tokenizer, 400, depth, n_filler, probes.rng_for(0, "P3", 400, 0)
        )
        again = probes.p3_sample(
            tokenizer, 400, depth, n_filler, probes.rng_for(0, "P3", 400, 0)
        )
        assert (prompt, key, answer) == again
        assert 390 <= len(prompt) <= 400 - probes.PASSKEY_NEW_TOKENS
        text = tokenizer.decode(prompt)
        assert text.startswith(probes.PASSKEY_INTRO + "\n")
        assert text.endswith("\n" + probes.PASSKEY_QUESTION)
        assert text.count(str(key)) == 2 and tokenizer.decode(answer) == f" {key}"
        before, after = text.split(f"The pass key is {key}.")
        filler_before = len(before) - len(probes.PASSKEY_INTRO) - 2
        filler_after = len(after.split("\n")[1])
        share = filler_before / (filler_before + filler_after)
        assert abs(share - depth) < 0.02


def test_b6_a_run_writes_its_record_and_the_same_samples_twice(
    tiny_exports, pool_file, tmp_path
):
    probes = probes_module()
    windows = b6_windows(count=6).astype(np.uint16)
    data = tmp_path / f"long_eval_{B5_LENGTH}.u16"
    windows.tofile(data)
    argv = [
        "--export",
        tiny_exports["ame"],
        "--sequence-length",
        str(B5_LENGTH),
        "--data",
        str(data),
        "--token-counts",
        pool_file,
        "--samples",
        "4",
        "--distances",
        "64",
        "256",
        "--contexts",
        "400",
        "--depths",
        "0.5",
        "--passkey-samples",
        "3",
        "--device",
        "cpu",
    ]
    records = []
    for out in ("a", "b"):
        probes.main([*argv, "--out", str(tmp_path / out)], tokenizer=CharTokenizer())
        name = f"L{B5_LENGTH}.slopes-trained.probes"
        records.append(json.load(open(tmp_path / out / "tiny_ame" / f"{name}.json")))
        arrays = np.load(tmp_path / out / "tiny_ame" / f"{name}.npz")
        assert arrays["P1_hit"].shape == (2, 4) and arrays["P3_hit"].shape == (1, 1, 3)
    for probe in ("P1", "P2a", "P2b", "P3"):
        assert (
            records[0][probe]["samples_sha256"] == records[1][probe]["samples_sha256"]
        )
    assert set(records[0]["P2a"]["by_distance"]) == {"64", "256"}
    hits = records[0]["P2b"]["by_distance"]["256"]["hits"]
    assert 0.0 <= hits <= 1.0
    assert records[0]["P1"] == {
        **records[1]["P1"],
        **_same_provenance(records[0]["P1"]),
    }


def _same_provenance(part):
    keys = ("created_at", "code_commit", "slurm_job_id", "host", "gpu")
    return {key: part[key] for key in keys}


def test_b6_wilson_is_the_textbook_interval():
    probes = probes_module()
    low, high = probes.wilson(0.5, 100)
    assert low == pytest.approx(0.4038, abs=1e-4) and high == pytest.approx(
        0.5962, abs=1e-4
    )
    low, high = probes.wilson(0.0, 20)
    assert low == pytest.approx(0.0, abs=1e-12) and high == pytest.approx(
        0.1611, abs=1e-4
    )


# ---------------------------------------------------------------------------
# B7: scripts/context_tables.py, on records written as eval_context.py writes them.

B7_WINDOWS = 300
B7_SCORED = 8


def b7_scores(loss, far_gain, rest_gain, noise, seed):
    """Arrays as score_windows returns them: per-target losses around `loss`, the
    first two targets of every window far copies with gain `far_gain`."""
    rng = np.random.default_rng(seed)
    shape = (B7_WINDOWS, B7_SCORED)
    full = loss + noise * rng.standard_normal(shape)
    far = np.zeros(shape, bool)
    far[:, :2] = True
    near = np.zeros(shape, bool)
    near[:, 2] = True
    gain = np.where(far, far_gain, rest_gain) + noise * rng.standard_normal(shape)
    return {
        "full": full.astype(np.float32),
        "short_2048": (full + gain).astype(np.float32),
        "far_2048": far,
        "near_2048": near,
        "bin_sum": np.full((B7_WINDOWS, 1), loss * 10.0),
        "edges": np.array([0, 10]),
    }


def b7_write(eval_dir, run, tag, scores, tau=1.0, rows_2k=None):
    folder = os.path.join(str(eval_dir), run)
    os.makedirs(folder, exist_ok=True)
    np.savez(os.path.join(folder, f"{tag}.npz"), **scores)
    identity = {"export": f"/nowhere/{run}", "run_id": run, "tag": tag}
    identity["setting"] = lc.Setting(
        slopes="rebuilt", tau_scale=tau, tau_min_horizon=None if tau == 1 else 2048
    ).as_dict()
    lc.merge_record(
        os.path.join(folder, f"{tag}.json"), identity, "long", lc.summarize(scores)
    )
    if rows_2k is not None:
        np.savez(os.path.join(folder, f"{tag}.holdout2k.npz"), rows=rows_2k)
        lc.merge_record(
            os.path.join(folder, f"{tag}.json"),
            identity,
            "holdout2k",
            {"holdout_ce": float(rows_2k.mean())},
        )


def test_b7_compare_pairs_the_documents(tmp_path, capsys):
    tables = load_script("context_tables")
    rng = np.random.default_rng(9)
    rows_a = 3.0 + 0.1 * rng.standard_normal(512)
    rows_b = rows_a - 0.05 + 0.001 * rng.standard_normal(512)
    b7_write(tmp_path, "ame", "t", b7_scores(3.2, 0.30, 0.05, 0.01, 0), rows_2k=rows_a)
    b7_write(
        tmp_path, "dense", "t", b7_scores(3.1, 0.60, 0.10, 0.01, 1), rows_2k=rows_b
    )
    a = tables.load(str(tmp_path), "ame:t")
    b = tables.load(str(tmp_path), "dense:t")
    text = tables.compare(a, b, band=0.022)
    assert "| Loss at 8k |" in text and "| R = gain(A) / gain(B) |" in text
    estimate, low, high = lc.bootstrap_ci(a.full().mean(1) - b.full().mean(1))
    assert abs(estimate - (a.full().mean() - b.full().mean())) < 1e-12
    assert low < estimate < high and low > 0.09  # 0.1 apart, far beyond the band
    ratio, low, high = tables.bootstrap_ratio(a.gain().mean(1), b.gain().mean(1))
    expected = (0.30 * 2 + 0.05 * 6) / (0.60 * 2 + 0.10 * 6)
    assert abs(ratio - expected) < 0.01 and low < ratio < high
    far = a.arrays["far_2048"]
    far_ratio, _, _ = tables.bootstrap_ratio(
        (a.gain() * far).sum(1), (b.gain() * far).sum(1)
    )
    assert abs(far_ratio - 0.5) < 0.01
    gap, low, high = tables.gap_difference(a.full(), b.full(), rows_a, rows_b)
    assert abs(gap - ((a.full().mean() - b.full().mean()) - 0.05)) < 1e-3
    tables.main(["--eval", str(tmp_path), "rows", "ame:t", "dense:t"])
    printed = capsys.readouterr().out
    assert printed.count("\n| ame | t |") == 1 and "| dense | t |" in printed


def test_b7_compare_of_a_2k_score_alone_pairs_the_rows(tmp_path):
    """A control's 2k score has no long-document scores: compare gives the paired
    2k row alone, and still refuses a pair without 2k scores."""
    tables = load_script("context_tables")
    rng = np.random.default_rng(3)
    rows_a = 3.0 + 0.1 * rng.standard_normal(512)
    rows_b = rows_a + 0.004 + 0.001 * rng.standard_normal(512)
    b7_write(tmp_path, "ext", "t", b7_scores(3.2, 0.3, 0.05, 0.01, 0), rows_2k=rows_a)
    folder = tmp_path / "ctl"
    folder.mkdir()
    np.savez(folder / "L2049.holdout2k.npz", rows=rows_b)
    lc.merge_record(
        str(folder / "L2049.json"),
        {"export": "/nowhere/ctl", "run_id": "ctl", "tag": "L2049"},
        "holdout2k",
        {"holdout_ce": float(rows_b.mean())},
    )
    a = tables.load(str(tmp_path), "ext:t")
    b = tables.load(str(tmp_path), "ctl:L2049")
    text = tables.compare(a, b, band=0.022)
    estimate, low, high = lc.bootstrap_ci(rows_a - rows_b)
    assert "| Loss at 2k |" in text and "| Loss at 8k |" not in text
    assert tables.ci(estimate, low, high) in text
    assert high < 0  # 0.004 apart on paired rows: the CI excludes 0
    b7_write(tmp_path, "plain", "t", b7_scores(3.2, 0.3, 0.05, 0.01, 0))
    with pytest.raises(SystemExit, match="long-document scores"):
        tables.compare(b, tables.load(str(tmp_path), "plain:t"), band=0.022)


def test_b7_compare_refuses_different_windows(tmp_path):
    tables = load_script("context_tables")
    other = b7_scores(3.1, 0.6, 0.1, 0.01, 1)
    other["far_2048"] = np.roll(other["far_2048"], 1, axis=1)
    b7_write(tmp_path, "a", "t", b7_scores(3.2, 0.3, 0.05, 0.01, 0))
    b7_write(tmp_path, "b", "t", other)
    with pytest.raises(SystemExit, match="masks differ"):
        tables.compare(
            tables.load(str(tmp_path), "a:t"), tables.load(str(tmp_path), "b:t"), 0.022
        )


@pytest.mark.parametrize(
    "third_far, pick",
    [
        (0.5, "rebuilt-1.5"),  # level on loss with the best, larger far-copy gain
        (0.2, "rebuilt-1.25"),  # level on both: the smaller tau factor
    ],
)
def test_b7_settings_follow_table_1(tmp_path, third_far, pick):
    tables = load_script("context_tables")
    runs = ["m1", "m2", "m3"]
    for k, run in enumerate(runs):
        b7_write(tmp_path, run, "trained", b7_scores(3.3, 0.0, 0.0, 0.02, 10 + k))
        b7_write(
            tmp_path,
            run,
            "rebuilt-1.25",
            b7_scores(3.0, 0.2, 0.02, 0.02, 20 + k),
            tau=1.25,
        )
        b7_write(
            tmp_path,
            run,
            "rebuilt-1.5",
            b7_scores(3.0, third_far, 0.02, 0.02, 30 + k),
            tau=1.5,
        )
    text, chosen = tables.settings(
        str(tmp_path), runs, ["trained", "rebuilt-1.25", "rebuilt-1.5"]
    )
    assert chosen == pick, text


# ---------------------------------------------------------------------------
# B8: configs/ctx_extend. Each config is its start model's own config plus the
# plan's recipe: composed, the two differ in the recipe's keys only.

import yaml  # noqa: E402

CTX_CONFIGS = os.path.join(fx.REPO_ROOT, "configs", "ctx_extend")

# What an extension or a control may change in its start model's config.
RECIPE_KEYS = {
    "common.batch_size",
    "common.sequence_length",
    "downstream.tasks",
    "infrastructure.metric_logger.name",
    "infrastructure.metric_logger.tags",
    "infrastructure.slurm.job-name",
    "infrastructure.slurm.time",
    "model.encoder.block_fn.attention_fn.seq_len",
    "trainer.checkpoint.requeue",
    "trainer.checkpoint.resume",
    "trainer.checkpoint.save.export_path",
    "trainer.checkpoint.save.interval",
    "trainer.checkpoint.save.path",
    "trainer.eval_dataloader.dataset.max_samples",
    "trainer.eval_dataloader.dataset.sequence_length",
    "trainer.eval_dataloader.total_batch_size",
    "trainer.learning_rate",
    "trainer.n_steps",
    "trainer.n_tokens_b",
    "trainer.scheduler.warmup_steps",
    "trainer.train_dataloader.dataset.long_rows",
    "trainer.train_dataloader.dataset.seed",
    "trainer.train_dataloader.dataset.sequence_length",
    "trainer.train_dataloader.dataset.split_rows",
    "trainer.train_dataloader.total_batch_size",
}
ROPE_KEYS = {
    "model.encoder.block_fn.attention_fn.rope_scaling",
    "model.encoder.block_fn.attention_fn.rope_base",
}


# S7's runs, from scratch (tested below, by test_s7_*): F1-F4.
S7_CONFIGS = {
    "pre_ame_gqa_h12_hf16": ("ame_kv", "ame_gqa_h12"),
    "ext8k_ame_gqa_h12_hf16": ("ctx_extend", "ext8k_ame_gqa_h12"),
    "pre8k_ame_gqa_h12": ("ame_kv", "ame_gqa_h12"),
    "pre8k_dense_h12": ("ame_gate", "dense_h12_Aelem_sig_lr7"),
}


def ctx_configs():
    """The extensions and controls of S3-S5 (B8)."""
    return sorted(
        name[: -len(".yaml")]
        for name in os.listdir(CTX_CONFIGS)
        if name.endswith(".yaml")
        and not name.startswith("_")
        and name[: -len(".yaml")] not in S7_CONFIGS
    )


def composed_config(directory, name, overrides=()):
    import resolver  # noqa: F401

    with initialize_config_dir(
        version_base=None, config_dir=os.path.join(fx.REPO_ROOT, "configs", directory)
    ):
        cfg = compose(config_name=name, overrides=list(overrides))
    return OmegaConf.to_container(cfg, resolve=True)


def base_of(name):
    """The start model's config: the first entry of the defaults list."""
    with open(os.path.join(CTX_CONFIGS, f"{name}.yaml")) as f:
        first = yaml.safe_load(f)["defaults"][0]
    ((group, base),) = first.items()
    return group.split("/")[1].split("@")[0], base


def leaf_differences(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = set()
        for key in set(a) | set(b):
            out |= leaf_differences(
                a.get(key, "<absent>"), b.get(key, "<absent>"), f"{path}.{key}"
            )
        return out
    return set() if a == b else {path.lstrip(".")}


def test_b8_the_configs_are_the_ones_the_plan_names():
    assert ctx_configs() == [
        "ctl2k_ame_gqa_1gpu_h16",
        "ctl2k_ame_gqa_h12",
        "ctl2k_ame_gqa_h16",
        "ctl2k_ame_gqka_h12",
        "ctl2k_ame_gqka_h16",
        "ctl2k_ame_mha_h12",
        "ctl2k_dense_h12",
        "ctl2k_dense_h16",
        "ext8k_ame_gqa_h12",
        "ext8k_ame_gqa_h16",
        "ext8k_ame_gqka_h12",
        "ext8k_ame_gqka_h16",
        "ext8k_ame_mha_h12",
        "ext8k_dense_abf_h12",
        "ext8k_dense_abf_h16",
        "ext8k_dense_ntk_h12",
        "ext8k_dense_pi_h12",
    ]


@pytest.mark.parametrize("name", ctx_configs())
def test_b8_a_config_is_its_start_models_plus_the_recipe(name):
    config = composed_config("ctx_extend", name)
    base = composed_config(*base_of(name))
    changed = leaf_differences(config, base)
    allowed = RECIPE_KEYS | {
        k for k in changed if k.startswith("trainer.checkpoint.load.")
    }
    if "_dense_" in name and name.startswith("ext8k"):
        allowed |= ROPE_KEYS
    assert changed <= allowed, sorted(changed - allowed)

    trainer = config["trainer"]
    load = trainer["checkpoint"]["load"]
    assert load["only_weights"] is True and load["training_state_filename"] is None
    final_step = {"h12": 3814, "h16": 7629}[name.split("_")[-1]]
    assert load["path"].endswith(f"/step_{final_step}") and load["type"] == "nano"
    assert trainer["checkpoint"]["resume"] is None
    assert trainer["checkpoint"]["requeue"] is False
    assert trainer["checkpoint"]["save"]["interval"] == -1
    assert trainer["checkpoint"]["save"]["export_path"] == "export"
    assert trainer["n_steps"] is None and trainer["n_tokens_b"] == 1
    assert trainer["scheduler"]["warmup_steps"] == 50
    dataset = trainer["train_dataloader"]["dataset"]
    assert dataset["seed"] == 124
    assert dataset["long_rows"]["pattern"] == [True, True, False]
    assert dataset["long_rows"]["path"].endswith("/ctx_extend/data/long_train_8193.u16")
    assert config["downstream"]["tasks"] == "fast"
    assert trainer["eval_dataloader"]["dataset"]["seed"] == 123  # the held-out set
    family = "ame" if "_ame_" in name else "dense"
    tags = config["infrastructure"]["metric_logger"]["tags"]
    assert "ctx_extend" in tags and family in tags
    lr = int(trainer["learning_rate"])
    assert config["infrastructure"]["metric_logger"]["name"] == f"{name}_lr{lr}"
    attention = config["model"]["encoder"]["block_fn"]["attention_fn"]

    if name.startswith("ext8k"):
        assert config["common"]["sequence_length"] == 8193
        assert config["common"]["batch_size"] == 128
        assert trainer["eval_dataloader"]["dataset"]["max_samples"] == 2048
        assert "ext8k" in tags and "split_rows" not in dataset
        if family == "ame":
            assert load["rebuild_slopes"] is True
            assert load["far_tau_min_horizon"] == 2048
            assert lr == 10
        else:
            assert lr == 9 and not load["rebuild_slopes"]
            method = name.split("_")[2]
            expected = {
                "pi": ({"type": "linear", "factor": 4}, 10000),
                "ntk": (
                    {
                        "type": "llama3",
                        "factor": 4,
                        "original_max_position_embeddings": 2048,
                        "low_freq_factor": 1,
                        "high_freq_factor": 4,
                    },
                    10000,
                ),
                "abf": (None, 500000),
            }[method]
            assert (attention.get("rope_scaling"), attention["rope_base"]) == expected
    else:
        assert config["common"]["sequence_length"] == 2049
        assert config["common"]["batch_size"] == 512
        assert dataset["split_rows"] == 4 and "ctl2k" in tags
        assert not load["rebuild_slopes"] and load["far_tau_scale"] == 1.0
        assert "rope_scaling" not in attention and attention["rope_base"] == 10000


def test_b8_the_1gpu_h16_control_is_the_4gpu_one_but_for_the_parallelism():
    """ctl2k_ame_gqa_1gpu_h16 runs S5d's AME control on one GPU: its config is
    ctl2k_ame_gqa_h16's but for what ame_gqa_h16.yaml and ame_gqa_h16_4gpu.yaml
    differ in, the GPU count and what follows from it, and the names."""
    one = composed_config("ctx_extend", "ctl2k_ame_gqa_1gpu_h16")
    four = composed_config("ctx_extend", "ctl2k_ame_gqa_h16")
    parallelism = leaf_differences(
        composed_config("ame_kv", "ame_gqa_h16"),
        composed_config("ame_kv", "ame_gqa_h16_4gpu"),
    )
    assert parallelism == {
        "infrastructure.metric_logger.name",
        "infrastructure.metric_logger.tags",
        "infrastructure.slurm.gres",
        "infrastructure.slurm.job-name",
        "infrastructure.slurm.time",
        "trainer.autocast_bf16",
        "trainer.checkpoint.save.interval",
        "trainer.distributed",
        "trainer.gradient_accumulation_steps",
        "trainer.mem_parallel_size",
    }
    # The controls set the save interval (-1) themselves, so it does not differ.
    assert leaf_differences(one, four) == parallelism - {
        "trainer.checkpoint.save.interval"
    }
    assert one["trainer"]["checkpoint"]["load"] == four["trainer"]["checkpoint"]["load"]
    assert one["trainer"]["learning_rate"] == four["trainer"]["learning_rate"] == 10
    assert one["infrastructure"]["slurm"]["gres"] == "gpu:hopper:1"
    assert one["trainer"]["gradient_accumulation_steps"] == 32  # micro-batch 16
    assert one["trainer"]["mem_parallel_size"] == 1
    assert set(four["infrastructure"]["metric_logger"]["tags"]) - set(
        one["infrastructure"]["metric_logger"]["tags"]
    ) == {"4gpu"}


@pytest.mark.parametrize("name", ctx_configs())
def test_b8_every_config_passes_the_submit_check(name):
    """run_exp.py's check of a grid point: the schema, and 954 steps."""
    from src.definitions import check_point

    config = composed_config("ctx_extend", name, ["trainer.learning_rate=9"])
    checked = check_point(config)
    assert checked.trainer.n_steps == 954
    assert config["infrastructure"]["metric_logger"]["name"].endswith("_lr9")


def test_s7_the_configs_are_the_ones_on_disk():
    on_disk = {
        name[: -len(".yaml")]
        for name in os.listdir(CTX_CONFIGS)
        if name.endswith(".yaml") and not name.startswith("_")
    }
    assert set(S7_CONFIGS) <= on_disk
    assert on_disk - set(S7_CONFIGS) == set(ctx_configs())


F1_PATH = "/lustre/x/pre_ame_gqa_h12_hf16_lr8/checkpoint/1/0/step_3814"
S7_NAME_KEYS = {
    "infrastructure.metric_logger.name",
    "infrastructure.metric_logger.tags",
    "infrastructure.slurm.job-name",
    "infrastructure.slurm.time",
}
LENGTH_KEYS = {
    "common.batch_size",
    "common.sequence_length",
    "model.encoder.block_fn.attention_fn.seq_len",
    "trainer.eval_dataloader.dataset.max_samples",
    "trainer.eval_dataloader.dataset.sequence_length",
    "trainer.eval_dataloader.total_batch_size",
    "trainer.train_dataloader.dataset.long_rows",
    "trainer.train_dataloader.dataset.sequence_length",
    "trainer.train_dataloader.total_batch_size",
}


def s7_config(name):
    overrides = [f"trainer.checkpoint.load.path={F1_PATH}"] if "ext8k" in name else []
    return composed_config("ctx_extend", name, overrides)


@pytest.mark.parametrize("name", sorted(S7_CONFIGS))
def test_s7_a_config_is_its_start_recipe_plus_what_s7_changes(name):
    """F1 changes the ladder's top alone; F3 and F4 the length and the rows (F4 also
    how it checkpoints and scores); F2 is an S3 extension of F1 that keeps F1's
    slopes and tau."""
    config = s7_config(name)
    base = composed_config(*S7_CONFIGS[name])
    changed = leaf_differences(config, base) - S7_NAME_KEYS
    ame = config["common"]["attention"].get("ame", {})
    trainer = config["trainer"]
    dataset = trainer["train_dataloader"]["dataset"]
    tags = config["infrastructure"]["metric_logger"]["tags"]
    lr = int(trainer["learning_rate"])
    assert config["infrastructure"]["metric_logger"]["name"] == f"{name}_lr{lr}"
    assert "ctx_extend" in tags
    assert config["infrastructure"]["slurm"]["exclude"] == "r16-11"
    attention = config["model"]["encoder"]["block_fn"]["attention_fn"]

    # common.attention reaches the layers as the model's attention_fn.attention.
    hf16 = {
        "common.attention.ame.horizon_factor",
        "model.encoder.block_fn.attention_fn.attention.ame.horizon_factor",
    }
    if "hf16" in name:
        assert attention["attention"]["ame"]["horizon_factor"] == 16

    if name == "pre_ame_gqa_h12_hf16":
        assert changed == hf16
        assert ame["horizon_factor"] == 16 and lr == 8
        assert config["common"]["sequence_length"] == 2049
        assert attention["seq_len"] == 2049  # the ladder: 16 ... 16 x 2,049
    elif name == "ext8k_ame_gqa_h12_hf16":
        # The S3 extension of gqa, but from F1 and with F1's slopes and tau kept.
        assert changed == hf16 | {
            "trainer.learning_rate",
            "trainer.checkpoint.load.path",
            "trainer.checkpoint.load.rebuild_slopes",
            "trainer.checkpoint.load.far_tau_min_horizon",
        }
        load = trainer["checkpoint"]["load"]
        assert load["path"] == F1_PATH and load["only_weights"] is True
        assert load["rebuild_slopes"] is False and load["far_tau_scale"] == 1.0
        assert ame["horizon_factor"] == 16 and lr == 9
        assert "ext8k" in tags
    else:
        allowed = set(LENGTH_KEYS)
        if name == "pre8k_dense_h12":
            allowed |= {
                "downstream.tasks",
                "trainer.checkpoint.requeue",
                "trainer.checkpoint.resume",
                "trainer.checkpoint.save.export_path",
                "trainer.checkpoint.save.interval",
                "trainer.checkpoint.save.keep_last",
            }
        assert changed <= allowed, sorted(changed - allowed)
        assert config["common"]["sequence_length"] == 8193
        assert config["common"]["batch_size"] == 128
        assert trainer["gradient_accumulation_steps"] == 16  # 8 rows of 8,192
        assert trainer["n_steps"] == 3815 and trainer["n_tokens_b"] is None
        assert dataset["seed"] == 123  # pretraining's rows
        assert dataset["long_rows"]["pattern"] == [True, True, False]
        assert dataset["long_rows"]["path"].endswith(
            "/ctx_extend/data/pre8k/long_train_8193.u16"
        )
        assert trainer["eval_dataloader"]["dataset"]["max_samples"] == 2048
        assert trainer["checkpoint"]["resume"] == "auto"
        assert trainer["checkpoint"]["requeue"] is True
        assert trainer["checkpoint"]["save"]["export_path"] == "export"
        assert config["downstream"]["tasks"] == "fast"
        assert "pre8k" in tags
        if name == "pre8k_ame_gqa_h12":
            assert "horizon_factor" not in ame and lr == 8
        else:
            assert lr == 7 and attention["rope_base"] == 10000
            assert "rope_scaling" not in attention


@pytest.mark.parametrize("name", sorted(S7_CONFIGS))
def test_s7_every_config_passes_the_submit_check(name):
    """run_exp.py's check of a grid point: the schema, and the run's steps."""
    from src.definitions import check_point

    checked = check_point(s7_config(name))
    assert checked.trainer.n_steps == (954 if "ext8k" in name else 3815)


def test_s7_f1s_ladder_reaches_16_contexts():
    """horizon_factor 16 at 2,049 tokens gives the ladder a model built for 8,193
    with the default factor 4 has: the same 16-token bottom, a top within 0.04%."""
    from src.core.ame import DEFAULT_HORIZON_FACTOR, horizon_ladder

    tau = 1.0
    f1 = horizon_ladder(12, tau, 2049, 16, 16)
    at_8k = horizon_ladder(12, tau, 8193, 16, DEFAULT_HORIZON_FACTOR)
    assert DEFAULT_HORIZON_FACTOR == 4
    torch.testing.assert_close(tau / f1[0], torch.tensor(16.0))
    torch.testing.assert_close(tau / f1[-1], torch.tensor(16.0 * 2049))
    torch.testing.assert_close(f1, at_8k, rtol=4e-4, atol=0)


def test_s5a_the_lem_dense_h16_v6_config_is_doma3i9bs_but_for_the_cluster():
    """S5a pretrains dense v6 at h16 on LEM (configs/standard/dense_h16_4gpu.yaml) to
    pair with doma3i9b, trained on entropy from
    configs/ame_gate/dense_h16_Aelem_sig_4gpu_entropy_lr7.yaml. Model, data and
    training are the same: only where the run goes, the paths it reads the same data
    from, how it checkpoints, what it counts and what it scores afterwards differ."""
    from src.definitions import check_point

    lem = composed_config("standard", "dense_h16_4gpu")
    entropy = composed_config("ame_gate", "dense_h16_Aelem_sig_4gpu_entropy_lr7")
    assert lem["common"] == entropy["common"]
    assert lem["model"] == entropy["model"]
    differences = leaf_differences(lem, entropy)
    where = {
        d for d in differences if d.startswith(("infrastructure.", "cluster_switch."))
    }
    assert differences - where == {
        "downstream.tasks",
        "trainer.checkpoint.requeue",
        "trainer.checkpoint.resume",
        "trainer.checkpoint.save.export_path",
        "trainer.checkpoint.save.interval",
        "trainer.checkpoint.save.path",
        "trainer.count_token_updates",  # writes token_counts.pt, nothing else
        "trainer.eval_dataloader.dataset.path",
        "trainer.train_dataloader.dataset.path",
    }
    assert lem["trainer"]["learning_rate"] == entropy["trainer"]["learning_rate"] == 7
    assert lem["infrastructure"]["server"] == "lem"
    assert lem["infrastructure"]["slurm"]["exclude"] == "r16-11"
    assert lem["infrastructure"]["metric_logger"]["name"] == "std_dense_h16_lr7_v6_4gpu"
    assert check_point(lem).trainer.n_steps == entropy["trainer"]["n_steps"] == 7630


def test_b6_eval_settings_runs_each_setting_through_both_scripts(
    tiny_exports, pool_file, tmp_path
):
    runner = load_script("eval_settings")
    windows = b6_windows(count=6).astype(np.uint16)
    data = tmp_path / f"long_eval_{B5_LENGTH}.u16"
    windows.tofile(data)
    runner.main(
        [
            "--export",
            tiny_exports["ame"],
            "--out",
            str(tmp_path / "eval"),
            "--sequence-length",
            str(B5_LENGTH),
            "--data",
            str(data),
            "--token-counts",
            pool_file,
            "--probes",
            "--device",
            "cpu",
            "--setting",
            "--slopes trained",
            "--setting",
            "--slopes rebuilt --tau-scale 1.5 --tau-min-horizon 100",
            "--context-options",
            "--short 64 --scored 32",
            "--probe-options",
            "--samples 2 --distances 64 --contexts 400 --depths 0.5 "
            "--passkey-samples 2",
        ],
        tokenizer=CharTokenizer(),
    )
    run = tmp_path / "eval" / "tiny_ame"
    for tag in (
        f"L{B5_LENGTH}.slopes-trained",
        f"L{B5_LENGTH}.slopes-rebuilt.tau1.5-h100",
    ):
        record = json.load(open(run / f"{tag}.json"))
        assert record["long"]["short"]["64"]["far_copies"]["targets"] >= 0
        probes = json.load(open(run / f"{tag}.probes.json"))
        assert set(probes) >= {"P1", "P2a", "P2b", "P3"}
