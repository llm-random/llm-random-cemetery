"""AME with query and key vectors of another length than the values:
`attention.ame.bank_dhead` (src/core/ame.py, "Bank width";
documents/notes/ame_implementation.md).

A score table holds one number per pair of token ids however long the two vectors
behind it are, so the option sizes the memory banks and leaves everything that a
decoder with precomputed tables reads as it was. What can go wrong without failing
loudly:

- a row cut at the values' width: the element count still divides, and the heads
  read each other's channels;
- the distance bias moving with the width, so that comparing two widths also
  compares two position ladders;
- the attention readouts, which used to pass the keys through the value side;
- the FLOP count charging both halves of the score path one width;
- the default drifting: unset must stay the standard model, bit for bit.
"""

import math
import os

import pytest
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.errors import InstantiationException
from hydra.utils import instantiate
from omegaconf import OmegaConf

import resolver  # noqa: F401  (registers the eval resolver the configs use)
from src.core.ame import AMEAttention
from src.core.mfu import model_flops_per_token
from src.definitions import check_point, job_gpu_count

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VOCAB = 64
DIMS = dict(dmodel=32, q_heads=4, kv_heads=2, seq_len=10)
DHEAD = 8
LAYOUTS = {"mha_shaped": {}, "gqa": {"gqa": True}, "gqka": {"gqka": True}}
layouts = pytest.mark.parametrize("layout", LAYOUTS)
# Half of dhead and twice dhead, the two cases the runs compare.
widths = pytest.mark.parametrize("width", [DHEAD // 2, 2 * DHEAD])
# Dynamo and AOTAutograd with eager kernels, for the reason tests/test_ame_gates.py
# gives: inductor's CPU backward of the reference path corrupts the heap.
CPU_COMPILE_BACKEND = "aot_eager"


def _layer(seed=0, **options):
    torch.manual_seed(seed)
    options.setdefault("backend", "reference")
    return AMEAttention(**DIMS, vocab_size=VOCAB, **options)


def _moved(layer, seed=100):
    """Every constant-initialized parameter off its init: a test that compares two
    forwards must not pass on parameters that do nothing."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name in ("k_sink", "v_sink", "q_base", "k_base"):
            parameter = getattr(layer, name, None)
            if parameter is not None:
                parameter.copy_(torch.randn(parameter.shape, generator=generator))
        layer.tau.mul_(1 + 0.2 * torch.rand(layer.tau.shape, generator=generator))
        if layer.bank_gate == "confidence":
            for bank, heads in ((layer.q_bank, 4), (layer.k_bank, layer.k_heads)):
                trust = bank.weight[:, -heads:]
                trust.copy_(torch.randn(trust.shape, generator=generator))
    return layer


def _batch(batch=2, seed=1, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    token_ids = torch.randint(0, VOCAB, (batch, DIMS["seq_len"]), generator=generator)
    x = torch.randn(batch, DIMS["seq_len"], DIMS["dmodel"], generator=generator)
    return x.to(dtype), token_ids


# ---------------------------------------------------------------------------
# What takes the width, and what does not.


@layouts
@widths
def test_only_the_query_and_key_side_takes_the_width(width, layout):
    """The value side, W_O, tau, alpha, beta and the slopes keep their shapes: the
    cache is W_V's output, so it stays the same size."""
    standard = _layer(**LAYOUTS[layout])
    layer = _layer(bank_dhead=width, **LAYOUTS[layout])
    assert (layer.bank_dhead, layer.dhead) == (width, DHEAD)
    expected = {name: tuple(t.shape) for name, t in standard.state_dict().items()}
    expected["q_bank.weight"] = (VOCAB, 4 * width)
    expected["k_bank.weight"] = (VOCAB, layer.k_heads * width)
    expected["k_sink"] = (layer.k_heads, width)
    assert {n: tuple(t.shape) for n, t in layer.state_dict().items()} == expected


@widths
@pytest.mark.parametrize("bank_gate", ["confidence", "backoff", "context", "stem"])
def test_a_bank_gate_follows_the_width(bank_gate, width):
    expected = {
        "confidence": {"q_bank.weight": (VOCAB, 4 * width + 4)},
        "backoff": {"q_base": (4, width), "k_base": (4, width)},
        "context": {"gate.weight": (4, 32)},  # one value per head
        "stem": {"gate.weight": (4 * width, 32)},  # one per query channel
    }[bank_gate]
    layer = _layer(bank_gate=bank_gate, bank_dhead=width)
    shapes = {name: tuple(p.shape) for name, p in layer.named_parameters()}
    assert {name: shapes[name] for name in expected} == expected
    readout = {
        "confidence": "trust_k/mean",
        "backoff": "base_k_norm/h3",
        "context": "gate_bias/mean",
        "stem": "gate_weight/rms",
    }[bank_gate]
    assert readout in layer.instrumentation(_batch()[1])


@pytest.mark.parametrize("width", [4, 8, 16])
def test_the_width_is_the_rank_of_a_heads_score_table(width):
    """What the option buys. Every id once, as a query and as a key, gives each
    head's whole table (tau folded in, the shift pinned off)."""
    layer = _layer(bank_dhead=width, pin_alpha=True)
    every_id = torch.arange(VOCAB).view(1, -1)
    q, k, _ = layer._mixed_qkv(torch.zeros(1, VOCAB, 32), every_id)
    tables = (q @ k.transpose(-1, -2))[0].double()
    assert tables.shape == (4, VOCAB, VOCAB)
    assert torch.linalg.matrix_rank(tables, rtol=1e-5).tolist() == [width] * 4


@pytest.mark.parametrize("width", [32, 64, 128])
def test_scores_start_with_one_spread_and_the_distance_bias_stays(width):
    """tau = sqrt(width) puts the scores at std ~1 at every width. The slopes are
    the standard layer's, so two widths are compared under one distance bias, and
    the horizons tau / m start longer by sqrt(width / dhead)."""
    arguments = dict(dmodel=256, q_heads=4, kv_heads=4, seq_len=256, vocab_size=1024)
    torch.manual_seed(0)
    standard = AMEAttention(**arguments, pin_alpha=True)
    layer = AMEAttention(**arguments, pin_alpha=True, bank_dhead=width)
    assert layer.tau.tolist() == pytest.approx([math.sqrt(width)] * 4)
    assert torch.equal(layer.slopes, standard.slopes)
    torch.testing.assert_close(
        layer.horizons(), standard.horizons() * math.sqrt(width / 64)
    )
    token_ids = torch.randperm(1024)[:256].view(1, -1)
    q, k, _ = layer._mixed_qkv(torch.zeros(1, 256, 256), token_ids)
    assert (q @ k.transpose(-1, -2)).std().item() == pytest.approx(1.0, rel=0.05)


# ---------------------------------------------------------------------------
# The forward.


def _spec_forward(layer, x, token_ids):
    """The MHA-shaped forward one head at a time, with the two lengths written
    out. Naive on purpose; it shares no code with src/core/ame.py."""
    batch, seq_len = token_ids.shape
    width = layer.bank_dhead

    def shift1(z):  # [B, n, d]: position j takes j - 1, position 0 takes zero
        shifted = torch.zeros_like(z)
        shifted[:, 1:] = z[:, :-1]
        return shifted

    i = torch.arange(seq_len).view(-1, 1)
    j = torch.arange(seq_len).view(1, -1)
    q_rows, k_rows = layer.q_bank.weight[token_ids], layer.k_bank.weight[token_ids]
    values = x @ layer.v_proj.weight.T
    reads = []
    for h in range(4):
        q = q_rows[:, :, h * width : (h + 1) * width]
        k = k_rows[:, :, h * width : (h + 1) * width]
        v = values[:, :, h * DHEAD : (h + 1) * DHEAD]
        q = layer.tau[h] * q / q.norm(dim=-1, keepdim=True)
        k = k / k.norm(dim=-1, keepdim=True)
        k = layer.alpha[h, 0] * k + layer.alpha[h, 1] * shift1(k)
        v = layer.beta[h, 0] * v + layer.beta[h, 1] * shift1(v)
        scores = q @ k.transpose(1, 2) - layer.slopes[h] * (i - j)
        scores = scores.masked_fill(j > i, float("-inf"))
        scores = torch.cat([(q @ layer.k_sink[h]).unsqueeze(-1), scores], dim=-1)
        v = torch.cat([layer.v_sink[h].expand(batch, 1, DHEAD), v], dim=1)
        reads.append(scores.softmax(dim=-1) @ v)
    return torch.cat(reads, dim=-1) @ layer.o_proj.weight.T


@widths
@pytest.mark.parametrize("backend", ["reference", "flex"])
def test_the_forward_matches_a_literal_transcription(backend, width):
    layer = _moved(_layer(bank_dhead=width, backend=backend))
    x, token_ids = _batch()
    torch.testing.assert_close(
        layer(x, token_ids), _spec_forward(layer, x, token_ids), rtol=1e-5, atol=1e-6
    )


OPTIONS = [
    {},
    {"sink": False},
    {"bank_gate": "confidence"},
    {"bank_gate": "backoff"},
    {"bank_gate": "context"},
    {"bank_gate": "stem"},
    {"read_gate": "elementwise", "gate_activation": "sigmoid"},
    {"read_gate": "headwise", "output_gate": "elementwise"},
]


def _with_zeros_appended(narrow, options):
    """`narrow`'s function in a layer twice as wide: every query and key vector
    with zeros appended, every other parameter copied."""
    old, new = narrow.bank_dhead, 2 * narrow.bank_dhead
    layer = _layer(seed=7, backend=narrow.backend, bank_dhead=new, **options)
    # Before the copy below: the two layers were built with one distance bias.
    assert torch.equal(layer.slopes, narrow.slopes)

    def padded(rows, heads):  # [.., heads * old] -> [.., heads * new]
        return F.pad(rows.unflatten(-1, (heads, old)), (0, new - old)).flatten(-2)

    state = narrow.state_dict()
    for name in ("q_bank.weight", "k_bank.weight"):
        heads = 4 if name == "q_bank.weight" else narrow.k_heads
        rows, trust = state[name].split(
            [heads * old, state[name].shape[1] - heads * old], dim=1
        )
        state[name] = torch.cat([padded(rows, heads), trust], dim=1)
    for name in ("k_sink", "q_base", "k_base"):
        if name in state:
            state[name] = F.pad(state[name], (0, new - old))
    if narrow.bank_gate == "stem":
        state["gate.weight"] = padded(state["gate.weight"].T, 4).T
    layer.load_state_dict(state)
    return layer.to(narrow.tau.dtype)


@layouts
@pytest.mark.parametrize("backend", ["reference", "flex"])
@pytest.mark.parametrize(
    "options",
    OPTIONS,
    ids=lambda options: ",".join(f"{k}={v}" for k, v in options.items()) or "plain",
)
def test_a_wider_layer_contains_the_narrower_one(options, backend, layout):
    """The widths nest: with zeros in the new channels the wider layer is the
    narrower one, under every gate and head layout and on both kernels -- the
    outputs, the score matrix and the attention readouts. So a wider model that
    ends up worse did not lack the function."""
    options = {**options, **LAYOUTS[layout]}
    x, token_ids = _batch(dtype=torch.float64)
    for width in (DHEAD // 2, DHEAD):
        narrow = _moved(_layer(bank_dhead=width, backend=backend, **options)).double()
        wide = _with_zeros_appended(narrow, options)
        close = dict(rtol=1e-9, atol=1e-11)
        out = narrow(x, token_ids)
        torch.testing.assert_close(out, wide(x, token_ids), **close)
        if narrow.scores_read_hidden_state:
            continue
        torch.testing.assert_close(
            narrow.score_matrix(token_ids), wide.score_matrix(token_ids), **close
        )
        readout = narrow.attention_diagnostics(token_ids)
        assert "attention_entropy/normalized" in readout
        assert wide.attention_diagnostics(token_ids) == pytest.approx(readout)


@layouts
@widths
def test_every_channel_of_a_row_trains(width, layout):
    layer = _moved(_layer(bank_dhead=width, **LAYOUTS[layout]))
    x, token_ids = _batch()
    layer(x, token_ids).sum().backward()
    assert [n for n, p in layer.named_parameters() if p.grad is None] == []
    touched = token_ids.unique()
    untouched = [i for i in range(VOCAB) if i not in set(touched.tolist())]
    for bank in (layer.q_bank, layer.k_bank):
        assert (bank.weight.grad[touched].abs().sum(dim=0) > 0).all()
        assert bank.weight.grad[untouched].abs().max() == 0
    assert (layer.k_sink.grad.abs() > 0).all()


# ---------------------------------------------------------------------------
# Unset is the standard layer. (That the standard layer itself still initializes
# and runs as before is pinned by hash in tests/test_ame_gates.py.)


@layouts
def test_unset_and_dhead_are_the_standard_layer_bit_for_bit(layout):
    standard = _layer(seed=3, **LAYOUTS[layout])
    assert standard.bank_dhead == standard.dhead == DHEAD
    x, token_ids = _batch()
    for value in (None, DHEAD):
        layer = _layer(seed=3, bank_dhead=value, **LAYOUTS[layout])
        a, b = standard.state_dict(), layer.state_dict()
        assert list(a) == list(b)
        assert all(torch.equal(a[name], b[name]) for name in a)
        for backend in ("reference", "flex"):
            standard.backend = layer.backend = backend
            assert torch.equal(standard(x, token_ids), layer(x, token_ids))


@pytest.mark.parametrize("value", [0, -8, 8.0, "8", True])
def test_a_width_that_is_not_a_positive_integer_is_refused(value):
    with pytest.raises(ValueError, match="ame bank_dhead is the length of a query"):
        _layer(bank_dhead=value)


# ---------------------------------------------------------------------------
# The config path.


def _h4(overrides=(), device="cpu", seed=0):
    with initialize_config_dir(
        version_base=None,
        config_dir=os.path.join(REPO_ROOT, "configs", "_model", "h_balanced"),
    ):
        cfg = compose(
            config_name="h4",
            overrides=[
                "common.sequence_length=16",
                "common.vocab_size=96",
                "common.attention.type=ame",
                *overrides,
            ],
        )
    torch.manual_seed(seed)
    with torch.device(device):
        return instantiate(cfg.model, _convert_="all")


def _ame_layers(model):
    return [m for m in model.modules() if isinstance(m, AMEAttention)]


@pytest.mark.parametrize("width", [32, 128])
def test_the_option_reaches_every_layer_and_the_stack_trains(width):
    model = _h4([f"+common.attention.ame={{bank_dhead: {width}}}"])
    layers = _ame_layers(model)
    assert len(layers) == 4
    for layer in layers:
        assert (layer.bank_dhead, layer.dhead) == (width, 64)
        assert layer.q_bank.weight.shape == layer.k_bank.weight.shape == (96, 4 * width)
        assert layer.v_proj.weight.shape == layer.o_proj.weight.shape == (256, 256)
    ids = torch.randint(0, 96, (2, 16))
    loss = F.cross_entropy(model(ids).flatten(0, -2), ids.reshape(-1))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.parameters())


def test_a_bad_width_fails_when_the_model_is_built():
    with pytest.raises(InstantiationException, match="ame bank_dhead is the length"):
        _h4(["+common.attention.ame={bank_dhead: 64.5}"])


@pytest.mark.parametrize("width", [32, 128])
def test_the_flop_count_moves_by_the_qk_half_of_the_score_path(width):
    """6 * keys * H * (width - dhead) per layer, over 16 tokens and the sink. The
    banks are lookups, so their own size costs no FLOPs."""
    standard = _h4(device="meta")
    layer = _h4([f"+common.attention.ame={{bank_dhead: {width}}}"], device="meta")
    difference = model_flops_per_token(layer, 16) - model_flops_per_token(standard, 16)
    assert difference == 4 * 6 * 17 * 4 * (width - 64)


@widths
def test_a_layer_of_another_width_compiles_to_one_graph(width):
    torch._dynamo.reset()
    layer = _moved(_layer(bank_dhead=width))
    x, token_ids = _batch()
    eager = layer(x, token_ids)
    compiled = torch.compile(layer, fullgraph=True, backend=CPU_COMPILE_BACKEND)(
        x, token_ids
    )
    torch.testing.assert_close(compiled, eager, rtol=1e-5, atol=1e-6)
    compiled.sum().backward()
    assert all(p.grad is not None for p in layer.parameters())


@widths
@pytest.mark.parametrize("backend", ["reference", "flex"])
def test_a_layer_of_another_width_runs_under_bf16_autocast(backend, width):
    layer = _moved(_layer(bank_dhead=width, backend=backend))
    x, token_ids = _batch()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = layer(x, token_ids)
    assert out.dtype is torch.bfloat16
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# The shipped configs (configs/ame_bank_width/): the standard AME model with the
# banks at half, twice and four times the width.

# config -> (its standard twin, bank_dhead, GPUs)
CONFIGS = {
    "ame_qk256_h12": ("ame_h12", 256, 1),
    "ame_qk128_h12": ("ame_h12", 128, 1),
    "ame_qk32_h12": ("ame_h12", 32, 1),
    "ame_qk256_h16_4gpu": ("ame_h16_4gpu", 256, 4),
    "ame_qk128_h16_4gpu": ("ame_h16_4gpu", 128, 4),
    "ame_qk32_h16_4gpu": ("ame_h16_4gpu", 32, 4),
}
# Sequences per GPU and micro-step, where the banks' memory takes fewer than the
# standard model's 32 (h12, one GPU) or 16 (h16, four).
MICRO_BATCH = {"ame_qk256_h12": 8, "ame_qk128_h12": 16, "ame_qk256_h16_4gpu": 8}
configs = pytest.mark.parametrize("name", CONFIGS)
RUN_NAMES = {
    "infrastructure.slurm.job-name",
    "infrastructure.metric_logger.name",
    "infrastructure.metric_logger.tags",
}


def _compose(directory, name):
    with initialize_config_dir(
        version_base=None, config_dir=os.path.join(REPO_ROOT, "configs", directory)
    ):
        return compose(config_name=name)


def _meta_model(cfg):
    with torch.device("meta"):
        return instantiate(cfg.model, _convert_="all")


def _differences(a, b, path=""):
    """The dotted paths at which two plain containers differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        found = []
        for key in sorted(set(a) | set(b), key=str):
            where = f"{path}.{key}" if path else str(key)
            if key not in a or key not in b:
                found.append(where)
            else:
                found.extend(_differences(a[key], b[key], where))
        return found
    return [] if a == b else [path]


def _bank_parameters(model):
    return sum(
        p.numel()
        for m in _ame_layers(model)
        for p in (m.q_bank.weight, m.k_bank.weight)
    )


def _active_parameters(model):
    """Parameters a token's forward uses: a bank counts the one row it reads."""
    rows = sum(
        m.q_bank.embedding_dim + m.k_bank.embedding_dim for m in _ame_layers(model)
    )
    return sum(p.numel() for p in model.parameters()) - _bank_parameters(model) + rows


@configs
def test_a_config_is_its_standard_config_but_for_the_width(name):
    """Composed, unresolved: model, trainer, data and cluster are the standard's.
    The widest banks' memory takes a smaller micro-batch, and the optimizer step sees
    the same 512 sequences; at four times the width a run also gets a longer limit."""
    standard, width, gpus = CONFIGS[name]
    cfg, twin = _compose("ame_bank_width", name), _compose("standard", standard)
    a, b = (OmegaConf.to_container(c, resolve=False) for c in (cfg, twin))
    expected = RUN_NAMES | {"common.attention.ame.bank_dhead"}
    if name in MICRO_BATCH:
        expected |= {"trainer.gradient_accumulation_steps"}
        steps = a["trainer"]["gradient_accumulation_steps"]
        assert a["common"]["batch_size"] == 512 == MICRO_BATCH[name] * gpus * steps
    if width == 256:
        expected |= {"infrastructure.slurm.time"}
    assert set(_differences(a, b)) == expected
    assert a["common"]["attention"]["ame"]["bank_dhead"] == width
    run = f"bw_{name.replace('_4gpu', '')}_lr8_v5" + ("_4gpu" if gpus == 4 else "")
    assert a["infrastructure"]["metric_logger"]["name"] == run
    tags = a["infrastructure"]["metric_logger"]["tags"]
    assert {"ame_bank_width", f"qk{width}"} < set(tags)
    assert [t for t in tags if t not in ("ame_bank_width", f"qk{width}")] == [
        t for t in b["infrastructure"]["metric_logger"]["tags"] if t != "standard"
    ]
    assert job_gpu_count(cfg) == gpus
    check_point(a)  # run_exp's check


@configs
def test_a_config_changes_the_banks_and_not_the_active_model(name):
    """The banks grow with the width. The active parameters move by the channels that
    a Q row, a K row and the sink's key gain or lose, 0.045% at most, so the
    feed-forward stays the standard model's. So does the value side, and with it
    the cache."""
    standard, width, _ = CONFIGS[name]
    model = _meta_model(_compose("ame_bank_width", name))
    twin = _meta_model(_compose("standard", standard))
    h = len(_ame_layers(model))
    assert _bank_parameters(model) * 64 == _bank_parameters(twin) * width
    moved = _active_parameters(model) - _active_parameters(twin)
    assert moved == h * 3 * h * (width - 64)
    assert abs(moved) / _active_parameters(twin) < 5e-4
    for a, b in zip(_ame_layers(model), _ame_layers(twin)):
        assert a.v_proj.weight.shape == b.v_proj.weight.shape
        assert a.o_proj.weight.shape == b.o_proj.weight.shape
        assert torch.Size([a.q_heads, a.k_heads, a.v_heads]) == torch.Size([h] * 3)


# ---------------------------------------------------------------------------
# CUDA: the compiled flex kernel is the production path, and CPU cannot lower it
# with a backward (tests/test_ame.py).


@pytest.fixture
def fresh_dynamo():
    """torch compiles `flex_attention` at most 8 times per process and runs it
    uncompiled after that, so this file leaves its neighbours' count alone."""
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.mark.gpu
@layouts
@pytest.mark.parametrize("width", [32, 128, 256])
def test_on_cuda_the_kernel_takes_two_widths(width, layout, fresh_dynamo):
    """The production head width, 64, for the values, and the runs' bank widths: the
    compiled kernel, whose tiles depend on the width, agrees with the reference path
    in the output and in every parameter's gradient."""
    torch.manual_seed(0)
    layer = AMEAttention(
        dmodel=256,
        q_heads=4,
        kv_heads=2,
        seq_len=256,
        vocab_size=VOCAB,
        bank_dhead=width,
        bank_init_std=1.0,
        **LAYOUTS[layout],
    ).cuda()
    assert (layer.dhead, layer.bank_dhead) == (64, width)
    _moved_cuda(layer)
    generator = torch.Generator().manual_seed(1)
    token_ids = torch.randint(0, VOCAB, (2, 256), generator=generator).cuda()
    x = torch.randn(2, 256, 256, generator=generator).cuda()
    direction = torch.randn(2, 256, 256, generator=generator).cuda()

    def outcome(module, backend):
        layer.backend = backend
        layer.zero_grad(set_to_none=True)
        out = module(x, token_ids)
        (out * direction).sum().backward()
        return out.detach(), {n: p.grad.clone() for n, p in layer.named_parameters()}

    reference, reference_grads = outcome(layer, "reference")
    auto, auto_grads = outcome(layer, "auto")  # flex on CUDA
    whole, whole_grads = outcome(torch.compile(layer, fullgraph=True), "auto")
    for out, grads in ((auto, auto_grads), (whole, whole_grads)):
        torch.testing.assert_close(out, reference, rtol=1e-4, atol=1e-5)
        for name, want in reference_grads.items():
            scale = want.abs().max().item()
            assert scale > 0, f"{name} has no gradient"
            worst = (grads[name] - want).abs().max().item()
            assert worst <= 1e-3 * scale, f"{name}: {worst / scale:.2e} off"
    layer.backend = "auto"
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        bf16 = layer(x, token_ids).float()
    relative = ((auto - bf16).abs().max() / auto.abs().max()).item()
    assert relative < 0.05, f"bf16 diverges from fp32 by {relative:.2e}"


def _moved_cuda(layer):
    """The sinks off zero, drawn on the CPU."""
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for sink in (layer.k_sink, layer.v_sink):
            sink.copy_(torch.randn(sink.shape, generator=generator))
