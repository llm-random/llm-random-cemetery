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
