"""GDN-2 (src/core/gdn2.py), the linear-time baseline for AME.

documents/notes/gdn2_baseline_plan.md. First the recurrence: the reference loop against
the state equation written out with matrices, what each gate does, and the kernel path's
errors. The layer, the registry and the cost follow. The kernel itself runs on CUDA only,
so its tests are at the end, marked `gpu`; they need fla-core on PYTHONPATH
(scripts/gdn2_pylib.sh) and fail without it.
"""

import math
import os
import sys
import types

import pytest
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

import resolver  # noqa: F401
from src.core import gdn2
from src.core.attention import build_attention
from src.core.gdn2 import GatedDeltaNet2, gdn2_recurrence, gdn2_reference
from src.core.mfu import model_flops_per_token
from src.core.model import parameter_groups

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NAMES = ("q", "k", "v", "g", "b", "w")


def _inputs(batch, tokens, heads, n, m=None, seed=0, dtype=torch.float64):
    """The six inputs, spread as fla's own test draws them: v ~ 0.5 N(0, 1), g =
    logsigmoid(N(0, 1)), both gates ~ U(0, 1). q and k are left unnormalized."""
    generator = torch.Generator().manual_seed(seed)
    keys, values = (batch, tokens, heads, n), (batch, tokens, heads, m or n)

    def normal(shape):
        return torch.randn(shape, generator=generator, dtype=torch.float64)

    def uniform(shape):
        return torch.rand(shape, generator=generator, dtype=torch.float64)

    drawn = {
        "q": normal(keys),
        "k": normal(keys),
        "v": 0.5 * normal(values),
        "g": F.logsigmoid(normal(keys)),
        "b": uniform(keys),
        "w": uniform(values),
    }
    return {name: x.to(dtype) for name, x in drawn.items()}


def _leaves(inputs):
    return {name: x.detach().clone().requires_grad_(True) for name, x in inputs.items()}


def _with_gradients(fn, inputs, seed=1):
    """The output, and the gradient of <output, a fixed random tensor> for each input."""
    x = _leaves(inputs)
    out = fn(*(x[name] for name in NAMES))
    generator = torch.Generator(out.device).manual_seed(seed)
    target = torch.randn(out.shape, generator=generator, device=out.device)
    (out * target.to(out.dtype)).sum().backward()
    return {"out": out.detach(), **{f"d{name}": x[name].grad for name in NAMES}}


def _with_matrices(q, k, v, g, b, w):
    """S_t = (I - k_t (b_t * k_t)^T) Diag(exp g_t) S_(t-1) + k_t (w_t * v_t)^T and
    o_t = S_t^T q_t / sqrt(n), one sequence and head at a time."""
    batch, tokens, heads, n = k.shape
    identity = torch.eye(n, dtype=k.dtype)

    def unit(x):
        return x / torch.sqrt(torch.dot(x, x) + 1e-6)

    rows = []
    for i in range(batch):
        for h in range(heads):
            state = torch.zeros(n, v.shape[-1], dtype=k.dtype)
            for t in range(tokens):
                query, key = unit(q[i, t, h]), unit(k[i, t, h])
                erase = identity - torch.outer(key, b[i, t, h] * key)
                write = torch.outer(key, w[i, t, h] * v[i, t, h])
                state = erase @ torch.diag(g[i, t, h].exp()) @ state + write
                rows.append(state.T @ query / math.sqrt(n))
    return torch.stack(rows).view(batch, heads, tokens, -1).transpose(1, 2)


@pytest.mark.parametrize("shape", [(2, 9, 3, 6, 6), (1, 7, 2, 8, 5)])
def test_the_loop_is_the_state_equation(shape):
    """Output and every gradient, in fp64; the second case has values of another width."""
    inputs = _inputs(*shape)
    expected = _with_gradients(_with_matrices, inputs)
    actual = _with_gradients(gdn2_reference, inputs)
    for name, value in expected.items():
        torch.testing.assert_close(actual[name], value, rtol=0, atol=1e-10)


# ---------------------------------------------------------------------------
# What the gates do, read back with the keys themselves. The keys are long, so that the
# 1e-6 inside the normalization vanishes and they count as unit vectors.

KEY = torch.tensor([3.0, 4.0, 0.0, 0.0], dtype=torch.float64) * 1e4
ORTHOGONAL = torch.tensor([4.0, -3.0, 0.0, 0.0], dtype=torch.float64) * 1e4
FIRST = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
SECOND = torch.tensor([-0.25, 3.0, 2.0], dtype=torch.float64)


def _read_back(keys, values, queries, b, w=1.0, g=0.0):
    """One head, one sequence: what each query reads, with the output's 1/sqrt(n) taken
    back. b, w and g are scalars or one value per channel (and token)."""
    k, v, q = (torch.stack(x)[None, :, None] for x in (keys, values, queries))

    def spread(x, like):
        return torch.as_tensor(x, dtype=like.dtype).expand(like.shape[1:]).clone()[None]

    out = gdn2_reference(q, k, v, spread(g, k), spread(b, k), spread(w, v))
    return out[0, :, 0] * math.sqrt(k.shape[-1])


def _close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)


def test_the_erase_gate_decides_what_a_second_write_under_one_key_leaves():
    def second_read(b):
        return _read_back([KEY, KEY], [FIRST, SECOND], [KEY, KEY], b)[1]

    _close(second_read(1.0), SECOND)  # erased first: the new value replaces the old
    _close(second_read(0.0), FIRST + SECOND)  # nothing erased: they add up
    _close(second_read(0.25), 0.75 * FIRST + SECOND)
    # Per key channel: (b * k)^T k = 0.36 b_0 + 0.64 b_1 for the unit key (0.6, 0.8, 0, 0).
    _close(second_read([1.0, 0.0, 0.0, 0.0]), 0.64 * FIRST + SECOND)
    _close(second_read([0.0, 1.0, 1.0, 1.0]), 0.36 * FIRST + SECOND)


def test_an_erase_leaves_the_values_of_orthogonal_keys():
    reads = _read_back([KEY, ORTHOGONAL], [FIRST, SECOND], [ORTHOGONAL, KEY], b=1.0)
    _close(reads[0], torch.zeros(3, dtype=torch.float64))
    _close(reads[1], FIRST)


def test_the_write_gate_decides_what_is_written():
    def second_read(w):
        return _read_back([KEY, KEY], [FIRST, SECOND], [KEY, KEY], b=0.0, w=w)[1]

    _close(second_read(0.0), torch.zeros(3, dtype=torch.float64))
    # Per value channel.
    gate = torch.tensor([1.0, 0.0, 0.5], dtype=torch.float64)
    _close(second_read(gate), gate * (FIRST + SECOND))


def test_without_erasing_the_output_is_the_decayed_sum():
    """b = 0: o_t = sum_s (sum_i q_ti k_si exp(g_(s+1)i + ... + g_ti)) w_s v_s / sqrt(n)."""
    x = _inputs(2, 11, 3, 6, 4)
    out = gdn2_reference(
        x["q"], x["k"], x["v"], x["g"], torch.zeros_like(x["b"]), x["w"]
    )
    q, k = F.normalize(x["q"], dim=-1), F.normalize(x["k"], dim=-1)
    total = x["g"].cumsum(1)  # total_t - total_s = g_(s+1) + ... + g_t
    decay = (total[:, :, None] - total[:, None]).exp()  # [B, t, s, heads, n]
    scores = torch.einsum("bthi,bshi,btshi->btsh", q, k, decay)
    scores = scores * torch.ones(11, 11, dtype=torch.float64).tril()[None, :, :, None]
    expected = torch.einsum("btsh,bshj->bthj", scores, x["w"] * x["v"]) / math.sqrt(6)
    # F.normalize has no 1e-6 under its root, hence the looser bound.
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-6)


# ---------------------------------------------------------------------------
# Precision and the choice of the path.


@pytest.mark.parametrize("autocast", [False, True])
def test_the_loop_computes_in_fp32_or_better(autocast):
    """fp64 in gives fp64 out. bf16 in gives what fp32 gives on the same values, rounded
    once at the end: a state kept in bf16 would round at every token."""
    x = _inputs(2, 40, 2, 8)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        assert gdn2_reference(**x).dtype == torch.float64
        low = {name: t.to(torch.bfloat16) for name, t in x.items()}
        low["g"] = x["g"].float()  # as the layer passes it
        actual = gdn2_reference(**low)
    expected = gdn2_reference(**{name: t.float() for name, t in low.items()})
    assert expected.dtype == torch.float32
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected.to(torch.bfloat16))


def test_on_the_cpu_auto_takes_the_loop_and_the_kernel_is_an_error(monkeypatch):
    def load():
        raise AssertionError("fla must not be imported here: without a GPU it crashes")

    monkeypatch.setattr(gdn2, "_load_kernel", load)
    x = _inputs(1, 5, 2, 4)
    assert torch.equal(gdn2_recurrence(**x), gdn2_reference(**x))
    assert torch.equal(gdn2_recurrence(**x, backend="reference"), gdn2_reference(**x))
    with pytest.raises(RuntimeError, match="CUDA"):
        gdn2_recurrence(**x, backend="kernel")


class _Config:
    def __init__(self, num_warps):
        self.num_warps = num_warps


def _stand_in_for_fla(monkeypatch, version=gdn2.FLA_VERSION):
    """Modules with fla's names, and kernels with 2-, 4- and 8-warp variants."""
    from triton.runtime.autotuner import Heuristics

    modules = {
        name: types.ModuleType(name)
        for name in (
            "fla",
            "fla.ops",
            "fla.ops.common",
            "fla.ops.common.chunk_delta_h",
            "fla.ops.gdn2",
        )
    }
    for name, module in modules.items():
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(modules[parent], child, module)
        monkeypatch.setitem(sys.modules, name, module)
    modules["fla"].__version__ = version
    modules["fla"].__file__ = "/somewhere/fla/__init__.py"
    tuners = [
        types.SimpleNamespace(configs=[_Config(warps) for warps in (2, 4, 8, 8)])
        for _ in range(3)
    ]
    state_kernels = modules["fla.ops.common.chunk_delta_h"]
    forward, backward = gdn2._KERNELS_WITHOUT_8_WARPS
    wrapped = Heuristics(tuners[0], [], {})  # fla decorates some kernels this way
    setattr(state_kernels, forward, wrapped)
    setattr(state_kernels, backward, tuners[1])
    state_kernels.another_kernel = tuners[2]
    modules["fla.ops.gdn2"].chunk_gdn2 = object()
    monkeypatch.setattr(gdn2, "_kernel", None)
    return modules, tuners


def test_a_missing_fla_is_an_error_that_says_how_to_get_it(monkeypatch):
    monkeypatch.setattr(gdn2, "_kernel", None)
    monkeypatch.setitem(sys.modules, "fla", None)  # `import fla` raises
    with pytest.raises(ImportError, match=r"scripts/gdn2_pylib\.sh") as error:
        gdn2._load_kernel()
    assert "PYTHONPATH" in str(error.value)


def test_another_version_of_fla_is_an_error(monkeypatch):
    _stand_in_for_fla(monkeypatch, version="0.6.2")
    with pytest.raises(ImportError, match=r"0\.6\.2 was found at /somewhere"):
        gdn2._load_kernel()


def test_the_kernel_is_loaded_without_the_variants_that_do_not_compile(monkeypatch):
    modules, tuners = _stand_in_for_fla(monkeypatch)
    assert gdn2._load_kernel() is modules["fla.ops.gdn2"].chunk_gdn2
    warps = [[config.num_warps for config in tuner.configs] for tuner in tuners]
    assert warps == [[2, 4], [2, 4], [2, 4, 8, 8]]


# ---------------------------------------------------------------------------
# The layer.

TOKENS = 12


def _layer(dmodel=32, kv_heads=2, seed=0, **options):
    """dmodel / kv_heads is the head dim: two heads of 16 unless told otherwise."""
    torch.manual_seed(seed)
    return GatedDeltaNet2(dmodel, 2 * kv_heads, kv_heads, seq_len=TOKENS, **options)


def _x(layer, batch=2, tokens=TOKENS, seed=3):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, tokens, layer.dmodel, generator=generator)


def _randomized(layer, seed=5):
    """Every weight away from its init: the bias and the norm's weight start as 0 and 1,
    where a mistake in how they are used would not show."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in layer.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(0.3 * noise.to(parameter.dtype))
    return layer


@pytest.mark.parametrize("dmodel, kv_heads, n", [(32, 2, 16), (768, 6, 128)])
def test_the_layers_parameters(dmodel, kv_heads, n):
    """The document's table; the second case is h12's layer."""
    with torch.device("meta"):
        layer = _layer(dmodel, kv_heads)
    d, h = dmodel, dmodel // n
    assert (layer.head_dim, layer.q_heads, layer.kv_heads) == (n, h, h)
    expected = {
        **{f"{name}_proj.weight": (d, d) for name in "qkvobw"},
        "f_proj.0.weight": (n, d),
        "f_proj.1.weight": (d, n),
        "g_proj.0.weight": (n, d),
        "g_proj.1.weight": (d, n),
        "g_proj.1.bias": (d,),
        **{f"{name}_conv.weight": (d, 1, 4) for name in "qkv"},
        "A_log": (h,),
        "dt_bias": (d,),
        "norm.weight": (n,),
    }
    assert {k: tuple(p.shape) for k, p in layer.state_dict().items()} == expected
    count = sum(p.numel() for p in layer.parameters())
    assert count == 6 * d**2 + (4 * n + 14) * d + h + n
    if dmodel == 768:
        assert count == 3_943_046
    assert all(p.is_meta for p in layer.parameters())


def test_the_layers_init():
    layer = _layer(128, 4)
    for name, parameter in layer.named_parameters():
        if "_proj" in name and name.endswith("weight"):
            fan_out, fan_in = parameter.shape
            bound = 2**-2.5 * math.sqrt(6 / (fan_in + fan_out))  # Xavier uniform
            assert 0.97 * bound < parameter.abs().max() <= bound, name
            assert abs(parameter.std() / (bound / math.sqrt(3)) - 1) < 0.05, name
    assert torch.equal(layer.g_proj[1].bias, torch.zeros(128))
    assert torch.equal(layer.norm.weight, torch.ones(32))
    for conv in (layer.q_conv, layer.k_conv, layer.v_conv):  # PyTorch's own rule
        assert 0.45 < conv.weight.abs().max() <= 0.5
    rate, step = layer.A_log.exp(), F.softplus(layer.dt_bias)
    assert 1 <= rate.min() and rate.max() <= 16
    assert 0.00099 < step.min() < 0.002 and 0.05 < step.max() < 0.101
    again, other = _layer(128, 4), _layer(128, 4, seed=1)
    for (name, p), same, different in zip(
        layer.named_parameters(), again.parameters(), other.parameters()
    ):
        assert torch.equal(p, same), name
        if name not in ("g_proj.1.bias", "norm.weight"):
            assert not torch.equal(p, different), name


def _by_hand(layer, x):
    """The equations of the module docstring, with the layer's weights."""
    p = dict(layer.named_parameters())
    batch, tokens, d = x.shape

    def linear(name, y):
        return y @ p[f"{name}.weight"].T

    def heads(y):
        return y.reshape(batch, tokens, d // layer.head_dim, layer.head_dim)

    def convolved(name):
        taps = p[f"{name}_conv.weight"][:, 0].T  # one row per token seen, oldest first
        y = linear(f"{name}_proj", x)
        y = torch.cat([y.new_zeros(batch, len(taps) - 1, d), y], dim=1)
        out = [(taps * y[:, t : t + len(taps)]).sum(1) for t in range(tokens)]
        return torch.stack(out, dim=1)

    q, k, v = (heads(F.silu(convolved(name))) for name in "qkv")
    b, w = (heads(torch.sigmoid(linear(f"{name}_proj", x))) for name in "bw")
    step = F.softplus(linear("f_proj.1", linear("f_proj.0", x)) + p["dt_bias"])
    g = -p["A_log"].exp()[:, None] * heads(step)
    out = _with_matrices(q, k, v, g, b, w)
    out = p["norm.weight"] * out / (out.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    gate = linear("g_proj.1", linear("g_proj.0", x)) + p["g_proj.1.bias"]
    gate = F.silu(gate) if layer.output_gate == "silu" else torch.sigmoid(gate)
    return linear("o_proj", out.flatten(-2) * gate)


@pytest.mark.parametrize("output_gate", ["silu", "sigmoid"])
def test_the_layer_is_its_equations(output_gate):
    """In fp64, the output and the gradient of every parameter and of the input."""
    layer = _randomized(_layer(24, 3, output_gate=output_gate).double())
    results = []
    for forward in (layer, lambda y: _by_hand(layer, y)):
        layer.zero_grad(set_to_none=True)
        x = _x(layer).double().requires_grad_(True)
        out = forward(x)
        (out * torch.arange(out.numel()).view(out.shape).cos()).sum().backward()
        grads = {name: p.grad.clone() for name, p in layer.named_parameters()}
        results.append({"out": out.detach(), "x": x.grad, **grads})
    actual, expected = results
    for name, value in expected.items():
        assert value.abs().max() > 1e-6, name
        torch.testing.assert_close(actual[name], value, rtol=1e-9, atol=1e-11)


def test_the_output_gate_option_changes_the_output_and_no_parameter():
    silu, sigmoid = _layer(), _layer(output_gate="sigmoid")
    for (name, p), q in zip(silu.named_parameters(), sigmoid.parameters(), strict=True):
        assert torch.equal(p, q), name
    assert silu.output_gate == "silu", "the paper's, by default"
    assert not torch.allclose(silu(_x(silu)), sigmoid(_x(silu)))


def test_the_layer_never_looks_ahead():
    layer = _layer()
    x = _x(layer)
    before = layer(x)
    for t in (0, 5, TOKENS - 1):
        changed = x.clone()
        changed[:, t] += 1.0
        after = layer(changed)
        assert torch.equal(after[:, :t], before[:, :t])
        assert (after[:, t] != before[:, t]).any(-1).all()


def test_the_layer_takes_any_length():
    """A shorter input gives the longer one's first outputs; one token is enough."""
    layer = _layer()
    x = _x(layer)
    full = layer(x)
    for tokens in (1, 2, 7):
        torch.testing.assert_close(layer(x[:, :tokens]), full[:, :tokens])


@pytest.mark.parametrize("bf16_from", ["autocast", "fsdp2"])
def test_in_bf16_the_decay_stays_in_fp32(monkeypatch, bf16_from):
    """Both ways a run gets its bf16: autocast, with fp32 parameters, and FSDP2's mixed
    precision, which hands the layer bf16 parameters."""
    layer, seen = _layer(), {}
    x = _x(layer)
    if bf16_from == "fsdp2":
        layer, x = layer.to(torch.bfloat16), x.to(torch.bfloat16)

    def spy(*args):
        seen.update(zip((*NAMES, "backend"), args))
        return gdn2_recurrence(*args)

    monkeypatch.setattr(gdn2, "gdn2_recurrence", spy)
    with torch.autocast("cpu", torch.bfloat16, enabled=bf16_from == "autocast"):
        out = layer(x)
        raw = layer.f_proj(x)
    out.float().square().sum().backward()
    assert out.dtype == torch.bfloat16 and out.isfinite().all()
    assert all(p.grad.isfinite().all() for p in layer.parameters())
    # Everything after the two bf16 matmuls in fp32, from the parameters as they arrive.
    assert raw.dtype == torch.bfloat16 and seen["g"].dtype == torch.float32
    step = F.softplus(raw.float() + layer.dt_bias.float()).view_as(seen["g"])
    assert torch.equal(seen["g"], -layer.A_log.float().exp()[:, None] * step)
    assert (seen["g"] < 0).all()
    assert all(seen[name].dtype == torch.bfloat16 for name in "qkvbw")
    assert seen["backend"] == "auto"


@pytest.mark.parametrize(
    "options, key",
    [
        ({"head_dim": 24}, "head_dim"),  # does not divide 512
        ({"head_dim": 512}, "head_dim"),  # the kernel stops at 256
        ({"head_dim": 0}, "head_dim"),
        ({"conv_size": 0}, "conv_size"),
        ({"output_gate": "relu"}, "output_gate"),
        ({"backend": "cuda"}, "backend"),
    ],
)
def test_a_wrong_option_is_a_build_error_that_names_it(options, key):
    with torch.device("meta"), pytest.raises(ValueError, match=f"attention.gdn2.{key}"):
        _layer(512, 4, **options)


def test_head_dim_sets_the_number_of_heads():
    layer = _layer(32, 2, head_dim=8, conv_size=2)
    assert (layer.q_heads, layer.kv_heads, layer.head_dim) == (4, 4, 8)
    assert layer.q_conv.weight.shape == (32, 1, 2)
    assert layer(_x(layer)).shape == (2, TOKENS, 32)


# ---------------------------------------------------------------------------
# In the model: the registry, the three layouts, the optimizer and the cost. h4 has
# dmodel 256, 4 layers and 2 kv heads, so 2 GDN-2 heads of 128, and 16 tokens here.

VOCAB = 96
H4_TOKENS = 16
# The settings of configs/gdn2: base gdn2, and every 4th layer of the partner's type.
LAYOUTS = {
    "pure": ([], None),
    "dense31": (
        [
            "+common.attention.mix={type: gqa, layers: every_4th}",
            "+common.attention.gqa={qk_norm: true, shift: true}",
        ],
        "RoPEAttention",
    ),
    "ame31": (
        [
            "+common.attention.mix={type: ame, layers: every_4th}",
            "+common.attention.ame={shift: true, bank_init_std: 1.0e-4, "
            "read_gate: elementwise, gate_activation: sigmoid}",
        ],
        "AMEAttention",
    ),
}


def _h4_model(overrides=(), attention="gdn2", seed=0, device="cpu"):
    """An h4 model built as main.py builds one: torch.manual_seed, then instantiate."""
    with initialize_config_dir(
        version_base=None,
        config_dir=os.path.join(REPO_ROOT, "configs", "_model", "h_balanced"),
    ):
        cfg = compose(
            config_name="h4",
            overrides=[
                f"common.sequence_length={H4_TOKENS}",
                f"common.vocab_size={VOCAB}",
                f"common.attention.type={attention}",
                *overrides,
            ],
        )
    torch.manual_seed(seed)
    with torch.device(device):
        return instantiate(cfg.model, _convert_="all")


def _attention_layers(model):
    return [block.attention_layer.layer for block in model.encoder.blocks]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_each_layout_builds_its_layers(layout):
    overrides, partner = LAYOUTS[layout]
    layers = _attention_layers(_h4_model(overrides, device="meta"))
    names = [type(layer).__name__ for layer in layers]
    assert names == ["GatedDeltaNet2"] * 3 + [partner or "GatedDeltaNet2"]
    for layer in layers[:3]:
        assert (layer.q_heads, layer.head_dim, layer.backend) == (2, 128, "auto")
    if partner:
        # QK-norm (tau) and the shift (alpha, beta), set in the partner's own block,
        # reach its layer and no other.
        found = [
            {"tau", "alpha", "beta"} & set(dict(layer.named_parameters()))
            for layer in layers
        ]
        assert found == [set()] * 3 + [{"tau", "alpha", "beta"}]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_each_layout_trains_on_the_cpu(layout):
    model = _h4_model(LAYOUTS[layout][0])
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(0, VOCAB, (4, H4_TOKENS + 1), generator=generator)
    optimizer = torch.optim.AdamW(parameter_groups(model, 0.1), lr=1e-3)
    losses = []
    for _ in range(4):
        logits = model(ids[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None, name
            assert parameter.grad.isfinite().all(), name
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 0.1, losses


def _build(attention, dmodel=64, q_heads=4, kv_heads=2):
    return build_attention(
        0,
        attention=attention,
        n_blocks=1,
        dmodel=dmodel,
        q_heads=q_heads,
        kv_heads=kv_heads,
        seq_len=16,
        vocab_size=VOCAB,
    )


def test_the_options_block_reaches_every_gdn2_layer():
    options = {
        "head_dim": 64,
        "conv_size": 2,
        "output_gate": "sigmoid",
        "backend": "reference",
    }
    text = ", ".join(f"{key}: {value}" for key, value in options.items())
    overrides = [
        "+common.attention.mix={type: gdn2, layers: every_2nd}",
        f"+common.attention.gdn2={{{text}}}",
    ]
    layers = _attention_layers(_h4_model(overrides, attention="gqa", device="meta"))
    assert [type(x).__name__ for x in layers] == ["RoPEAttention", "GatedDeltaNet2"] * 2
    for layer in layers[1::2]:
        assert {key: getattr(layer, key) for key in options} == options
        assert layer.q_heads == 4


@pytest.mark.parametrize(
    "options, message",
    [
        ({"heads": 4}, r"unknown attention.gdn2 options \['heads'\].*head_dim"),
        # Not options of this type, whatever the stack-wide switches say.
        ({"qk_norm": True}, r"unknown attention.gdn2 options \['qk_norm'\]"),
        ({"head_dim": 48}, "attention.gdn2.head_dim=48 does not divide dmodel=64"),
        ({"head_dim": 512}, "attention.gdn2.head_dim=512"),
    ],
)
def test_a_wrong_options_block_is_a_build_error(options, message):
    with pytest.raises(ValueError, match=message):
        _build({"type": "gdn2", "gdn2": options})


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize("switch", ["qk_norm", "shift"])
@pytest.mark.parametrize("gdn2_is", ["base", "mix"])
def test_a_stack_wide_switch_on_a_gdn2_stack_is_a_build_error(gdn2_is, switch, value):
    """The switch promises every layer, and gdn2 has none of it. The error says where
    to set it."""
    base, mix = ("gdn2", "gqa") if gdn2_is == "base" else ("gqa", "gdn2")
    overrides = [
        f"+common.attention.mix={{type: {mix}, layers: every_4th}}",
        f"+common.attention.{switch}={str(value).lower()}",
    ]
    # Hydra reports the builder's ValueError as an InstantiationException around it.
    with pytest.raises(Exception, match=f"set {switch} in the attention.gqa or"):
        _h4_model(overrides, attention=base, device="meta")
    with pytest.raises(ValueError, match=f"attention.{switch}={value} sets every"):
        _build({"type": "gdn2", switch: value})


def test_only_the_decay_parameters_leave_weight_decay():
    model = _h4_model()
    names = {id(p): name for name, p in model.named_parameters()}
    decayed, undecayed = parameter_groups(model, 0.1)
    assert (decayed["weight_decay"], undecayed["weight_decay"]) == (0.1, 0.0)
    assert {names[id(p)] for p in undecayed["params"]} == {
        f"encoder.blocks.{i}.attention_layer.layer.{name}"
        for i in range(4)
        for name in ("A_log", "dt_bias")
    }
    assert len(decayed["params"]) + len(undecayed["params"]) == len(names)


def test_the_training_flops_by_hand():
    """6 per matmul weight, and 3 * (6 h n^2 + 24 d) per layer for the state and the
    convolutions, the same at every sequence length."""
    d, layers, h, n, dff = 256, 4, 2, 128, 1024
    matmuls = layers * (6 * d**2 + 4 * n * d + 3 * d * dff) + VOCAB * d
    recurrence = layers * 3 * (6 * h * n**2 + 24 * d)
    model = _h4_model(device="meta")
    for tokens in (H4_TOKENS, 2048):
        assert model_flops_per_token(model, tokens) == 6 * matmuls + recurrence


def test_in_a_hybrid_each_layer_reports_its_own_flops():
    """Three GDN-2 layers and one dense: the dense layer's scores grow with the sequence."""
    pure = _h4_model(device="meta")
    hybrid = _h4_model(LAYOUTS["dense31"][0], device="meta")
    d, h, n = 256, 2, 128
    gdn2_layer = 6 * (6 * d**2 + 4 * n * d) + 3 * (6 * h * n**2 + 24 * d)
    for tokens in (H4_TOKENS, 2048):
        dense_layer = 6 * 3 * d**2 + 12 * tokens * d
        difference = model_flops_per_token(hybrid, tokens) - model_flops_per_token(
            pure, tokens
        )
        assert difference == dense_layer - gdn2_layer
