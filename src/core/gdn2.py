"""Gated DeltaNet-2 (GDN-2): the sub-quadratic baseline for AME.

Hatamizadeh, Choi & Kautz, arXiv 2605.22791. The decisions behind this file, the checks
of its kernel and the matched feed-forward widths are in
documents/notes/gdn2_baseline_plan.md.

Attention looks back at every earlier token. GDN-2 keeps one matrix S per head instead,
`head_dim x head_dim`, as its whole memory of the sequence, so a token costs the same at
any position. With x the layer's normed input and `*` elementwise:

    q~, k~, v = silu(conv(W_q x)), silu(conv(W_k x)), silu(conv(W_v x))
    q, k      = q~ / sqrt(|q~|^2 + 1e-6),  k~ / sqrt(|k~|^2 + 1e-6)      per head
    g         = -exp(A_log) * softplus(W_f2 W_f1 x + dt_bias)            log-decay, < 0
    b, w      = sigmoid(W_b x), sigmoid(W_w x)                           erase, write
    S_t       = (I - k_t (b_t * k_t)^T) Diag(exp g_t) S_(t-1) + k_t (w_t * v_t)^T
    o_t       = S_t^T q_t / sqrt(head_dim)
    y         = W_o [RMSNorm(o_t) * silu(W_g2 W_g1 x + c)]

Per token: the state decays, what it holds under the key is erased as far as b says, the
value is written there as far as w says, and the query reads. Unlike the scalar gates of
its predecessors, g and b have one value per key channel and w one per value channel.
With b = w a scalar the rule is KDA's; with a scalar decay too, Gated DeltaNet v1's.

The recurrence exists twice (`gdn2_recurrence`):

- `gdn2_reference`: a PyTorch loop over tokens. It runs anywhere, and is what the kernel
  is checked against (tests/test_gdn2.py).
- the kernel: `chunk_gdn2` of fla-core 0.6.1 (flash-linear-attention, MIT), in Triton. It
  works on chunks of 64 tokens and runs on CUDA only. fla is not in our environment: its
  folder, built by scripts/gdn2_pylib.sh, goes on PYTHONPATH.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import RMSNorm

FLA_VERSION = "0.6.1"
# The kernel's own, inside both square roots.
QK_NORM_EPS = 1e-6

# Two kernels of fla.ops.common.chunk_delta_h. Triton's tuner tries every variant of a
# kernel and keeps the fastest, but Triton 3.3.1 crashes on their 8-warp variants, for
# bf16 inputs on an H100. Without those variants both keep 2 and 4 warps, all they had
# before fla 0.6.1. The rest were compared one by one with the token loop, at the head
# counts of h12, h16 and h20 (documents/notes/gdn2_baseline_plan.md, decision 10).
_KERNELS_WITHOUT_8_WARPS = (
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
    "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64",
)

BACKENDS = ("auto", "kernel", "reference")


def _unit(x):
    """x over its length, along the last dimension, as the kernel normalizes q and k."""
    return x / (x.square().sum(-1, keepdim=True) + QK_NORM_EPS).sqrt()


def gdn2_reference(q, k, v, g, b, w):
    """The recurrence as a loop over tokens, differentiable by autograd.

    q, k, g, b are `[B, T, heads, n]` and v, w `[B, T, heads, m]`; q and k come
    unnormalized, g is the log-decay. Returns o, shaped as v. Everything is computed in
    fp32, or in fp64 for fp64 inputs, also under autocast; o gets q's dtype back.
    """
    out_dtype = q.dtype
    dtype = torch.promote_types(out_dtype, torch.float32)
    with torch.autocast(q.device.type, enabled=False):
        q, k, v, g, b, w = (x.to(dtype) for x in (q, k, v, g, b, w))
        q, k = _unit(q), _unit(k)
        decay, erase, write = g.exp(), b * k, w * v
        batch, tokens, heads, n = k.shape
        state = v.new_zeros(batch, heads, n, v.shape[-1])
        reads = []
        for t in range(tokens):
            state = decay[:, t, :, :, None] * state
            erased = erase[:, t, :, None, :] @ state  # (b * k)^T S, a row per head
            change = write[:, t, :, None, :] - erased
            state = state + k[:, t, :, :, None] @ change
            reads.append(q[:, t, :, None, :] @ state)
        out = torch.cat(reads, dim=2).transpose(1, 2) * n**-0.5
    return out.to(out_dtype)


_kernel = None


def _load_kernel():
    """fla-core's `chunk_gdn2`, imported at the first call and not with this module:
    importing fla needs a GPU driver."""
    global _kernel
    if _kernel is None:
        try:
            import fla
            import fla.ops.common.chunk_delta_h as state_kernels
            from fla.ops.gdn2 import chunk_gdn2
        except ImportError as error:
            raise ImportError(
                f"the GDN-2 kernel needs fla-core {FLA_VERSION} ({error}). It is not in "
                "our environment: build its folder with scripts/gdn2_pylib.sh <dir> and "
                "put <dir> on PYTHONPATH"
            ) from error
        if fla.__version__ != FLA_VERSION:
            raise ImportError(
                f"the GDN-2 kernel was checked with fla-core {FLA_VERSION}, and "
                f"{fla.__version__} was found at {fla.__file__}"
            )
        for name in _KERNELS_WITHOUT_8_WARPS:
            tuner = _autotuner(getattr(state_kernels, name))
            tuner.configs = [c for c in tuner.configs if c.num_warps != 8]
        _kernel = chunk_gdn2
    return _kernel


def _autotuner(kernel):
    """The tuner of a decorated Triton kernel, which may sit inside heuristics."""
    from triton.runtime.autotuner import Heuristics

    while isinstance(kernel, Heuristics):
        kernel = kernel.fn
    return kernel


@torch.compiler.disable
def gdn2_recurrence(q, k, v, g, b, w, backend="auto"):
    """The recurrence on the path that `backend` names: `kernel`, `reference`, or `auto`,
    the kernel on CUDA and the reference elsewhere. Arguments and result as for
    `gdn2_reference`. The kernel also keeps its state in fp32."""
    if backend == "auto":
        backend = "kernel" if q.is_cuda else "reference"
    if backend == "reference":
        return gdn2_reference(q, k, v, g, b, w)
    if not q.is_cuda:
        raise RuntimeError(
            f"attention.gdn2.backend=kernel runs on CUDA only, and the input is on "
            f"{q.device}; auto picks the reference loop there"
        )
    out, _ = _load_kernel()(q, k, v, g, b, w, use_qk_l2norm_in_kernel=True)
    return out


# ---------------------------------------------------------------------------
# The layer.

# The paper's init for every linear layer: Xavier uniform with this gain, zero bias.
INIT_GAIN = 2**-2.5
# The kernel's limit on the key dim.
MAX_HEAD_DIM = 256
OUTPUT_GATES = {"silu": F.silu, "sigmoid": torch.sigmoid}


def _linear(in_features, out_features, bias=False):
    linear = nn.Linear(in_features, out_features, bias=bias)
    nn.init.xavier_uniform_(linear.weight, gain=INIT_GAIN)
    if bias:
        nn.init.zeros_(linear.bias)
    return linear


class CausalConv(nn.Conv1d):
    """One filter per channel over the last `size` tokens, on `[B, T, channels]`.

    nn.Conv1d's parameter and init, but computed as a sum of shifted products. Compiled,
    as every training is, that takes less than half the time of the GPU's own depthwise
    convolution: forward and backward through a whole h12 layer take 19.5 ms instead of
    22.6 (documents/notes/gdn2_baseline_plan.md, step 8).
    """

    def __init__(self, channels, size):
        super().__init__(channels, channels, size, groups=channels, bias=False)

    def forward(self, x):
        tokens, size = x.shape[1], self.kernel_size[0]
        # Summed in fp32 and rounded once, whatever dtype x and the weight come in.
        weight = self.weight[:, 0].to(torch.promote_types(x.dtype, torch.float32))
        padded = F.pad(x, (0, 0, size - 1, 0))  # zeros before the first token
        out = weight[:, 0] * padded[:, :tokens]  # the oldest token's share
        for i in range(1, size):
            out = out + weight[:, i] * padded[:, i : i + tokens]
        return out.to(x.dtype)


class GatedDeltaNet2(nn.Module):
    """One GDN-2 layer, `[B, T, dmodel] -> [B, T, dmodel]`; the module docstring has its
    equations.

    The constructor is the registry's (src/core/attention.py), and several of its
    arguments mean nothing here: `seq_len` and the rope settings, because order comes
    from the recurrence and the convolutions, and `init_scale`, because the layer keeps
    the paper's init. `q_heads` is not used either. `kv_heads` sets the default head dim,
    dmodel / kv_heads: 128 in the H family, the paper's.

    Options, the config's `attention.gdn2` block:

    - `head_dim`: at most 256, and a divisor of dmodel. There are dmodel / head_dim heads,
      and the state holds head_dim * dmodel numbers.
    - `conv_size` (4): how many tokens the causal per-channel convolution after W_q, W_k
      and W_v sees.
    - `output_gate`: `silu`, as the paper and NVIDIA's code, or `sigmoid`, as fla's layer.
    - `backend`: which path runs the recurrence (`gdn2_recurrence`).

    The decay is computed in fp32 from fp32 parameters. FSDP2's mixed precision hands the
    layer its parameters in bf16, so there `A_log` and `dt_bias` are rounded first, as
    every other per-head scale in this repo is, which moves a decay rate by up to about 2%.
    """

    # A log-rate and the bias of a softplus: weight decay would pull every head toward
    # one decay rate, whatever its gradient says.
    no_weight_decay_parameters = ("A_log", "dt_bias")

    def __init__(
        self,
        dmodel,
        q_heads,
        kv_heads,
        seq_len=None,
        rope_base=None,
        rope_scale_freqs=None,
        init_scale=None,
        *,
        head_dim=None,
        conv_size=4,
        output_gate="silu",
        backend="auto",
    ):
        super().__init__()
        head_dim = dmodel // kv_heads if head_dim is None else head_dim
        if not 1 <= head_dim <= MAX_HEAD_DIM:
            raise ValueError(
                f"attention.gdn2.head_dim={head_dim}: the kernel takes 1 to {MAX_HEAD_DIM}"
            )
        if dmodel % head_dim:
            raise ValueError(
                f"attention.gdn2.head_dim={head_dim} does not divide dmodel={dmodel}"
            )
        if conv_size < 1:
            raise ValueError(f"attention.gdn2.conv_size={conv_size} must be at least 1")
        for name, value, known in (
            ("output_gate", output_gate, OUTPUT_GATES),
            ("backend", backend, BACKENDS),
        ):
            if value not in known:
                raise ValueError(
                    f"unknown attention.gdn2.{name} {value!r}; expected {list(known)}"
                )
        self.dmodel = dmodel
        self.head_dim = head_dim
        # Under the names the dense layers use, for code that reads a model's shape.
        self.q_heads = self.kv_heads = dmodel // head_dim
        self.conv_size = conv_size
        self.output_gate = output_gate
        self.backend = backend

        self.q_proj = _linear(dmodel, dmodel)
        self.k_proj = _linear(dmodel, dmodel)
        self.v_proj = _linear(dmodel, dmodel)
        self.o_proj = _linear(dmodel, dmodel)
        self.b_proj = _linear(dmodel, dmodel)  # erase gate
        self.w_proj = _linear(dmodel, dmodel)  # write gate
        # The decay and the output gate are low-rank, through head_dim.
        self.f_proj = nn.Sequential(
            _linear(dmodel, head_dim), _linear(head_dim, dmodel)
        )
        self.g_proj = nn.Sequential(
            _linear(dmodel, head_dim), _linear(head_dim, dmodel, bias=True)
        )
        # PyTorch's init, as in both public implementations.
        self.q_conv = CausalConv(dmodel, conv_size)
        self.k_conv = CausalConv(dmodel, conv_size)
        self.v_conv = CausalConv(dmodel, conv_size)
        # exp(A_log) ~ U(1, 16) per head, and softplus(dt_bias) = dt, log-uniform in
        # [0.001, 0.1]: at W_f2 W_f1 x = 0 a channel keeps between 20% and 99.9% of its
        # state per token.
        self.A_log = nn.Parameter(torch.empty(self.q_heads).uniform_(1, 16).log())
        dt = torch.empty(dmodel).uniform_(math.log(1e-3), math.log(1e-1)).exp()
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.norm = RMSNorm(head_dim, eps=1e-5)

    def forward(self, x):
        batch, tokens, _ = x.shape
        heads = (batch, tokens, self.q_heads, self.head_dim)

        out = gdn2_recurrence(
            F.silu(self.q_conv(self.q_proj(x))).view(heads),
            F.silu(self.k_conv(self.k_proj(x))).view(heads),
            F.silu(self.v_conv(self.v_proj(x))).view(heads),
            self._log_decay(x),
            torch.sigmoid(self.b_proj(x)).view(heads),
            torch.sigmoid(self.w_proj(x)).view(heads),
            self.backend,
        )
        gate = OUTPUT_GATES[self.output_gate](self.g_proj(x))
        return self.o_proj(self.norm(out).flatten(-2) * gate)

    def _log_decay(self, x):
        """g, `[B, T, heads, head_dim]` and below 0, in fp32 or better whatever autocast
        says: a rate of 0.001 per token acts over a thousand tokens."""
        raw = self.f_proj(x)
        raw = raw.to(torch.promote_types(raw.dtype, torch.float32))
        step = F.softplus(raw + self.dt_bias)
        rate = self.A_log.to(raw.dtype).exp()[:, None]  # one per head
        return -rate * step.unflatten(-1, (self.q_heads, self.head_dim))

    def attention_score_flops_per_token(self, seq_len):
        """What src.core.mfu counts beside the matmuls, tripled for the backward as for
        dense attention: per head three products with the n x n state (the erase's read,
        the write, the query's read) at 2 n^2 each, and the three convolutions. The same
        at every sequence length. The extra work of the kernel inside its chunks is not
        counted."""
        state = 6 * self.q_heads * self.head_dim**2
        convolutions = 3 * 2 * self.conv_size * self.dmodel
        return 3 * (state + convolutions)

    def extra_repr(self):
        return (
            f"heads={self.q_heads}, head_dim={self.head_dim}, "
            f"conv_size={self.conv_size}, output_gate={self.output_gate}, "
            f"backend={self.backend}"
        )
