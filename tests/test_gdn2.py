"""GDN-2 (src/core/gdn2.py), the linear-time baseline for AME.

documents/notes/gdn2_baseline_plan.md. First the recurrence: the reference loop against
the state equation written out with matrices, what each gate does, and the kernel path's
errors. The layer, the registry and the cost follow. The kernel itself runs on CUDA only,
so its tests are at the end, marked `gpu`; they need fla-core on PYTHONPATH
(scripts/gdn2_pylib.sh) and fail without it.
"""

import math
import sys
import types

import pytest
import torch
import torch.nn.functional as F

from src.core import gdn2
from src.core.gdn2 import gdn2_recurrence, gdn2_reference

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
