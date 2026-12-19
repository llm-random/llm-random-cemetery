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

Four options of the layer make the kernel path faster without changing what it computes
(`GatedDeltaNet2`); documents/notes/gdn2_baseline_plan.md, "Raising pure GDN-2's MFU".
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


def gdn2_log_decay(raw, A_log, dt_bias):
    """g = -exp(A_log) * softplus(raw + dt_bias), from the pre-activation raw = W_f2 W_f1 x
    in heads, `[B, T, heads, n]`; A_log has one value per head, dt_bias one per channel.
    In fp32, or better if raw is: a rate of 0.001 per token acts over a thousand tokens.
    """
    raw = raw.to(torch.promote_types(raw.dtype, torch.float32))
    step = F.softplus(raw + dt_bias.view(raw.shape[-2:]))
    return -A_log.to(raw.dtype).exp()[:, None] * step


def _uses_kernel(x, backend):
    return backend == "kernel" or (backend == "auto" and x.is_cuda)


@torch.compiler.disable
def gdn2_recurrence(
    q, k, v, g, b, w, backend="auto", *, A_log=None, dt_bias=None, recompute=True
):
    """The recurrence on the path that `backend` names: `kernel`, `reference`, or `auto`,
    the kernel on CUDA and the reference elsewhere. Arguments and result as for
    `gdn2_reference`. The kernel also keeps its state in fp32.

    With `A_log` and `dt_bias`, g is the decay's pre-activation (`gdn2_log_decay`), which
    the kernel turns into the decay itself, in fp32, and differentiates for both. With
    `recompute=False` the kernel keeps the tensors of its forward that its backward needs
    instead of computing them again: six per call, 0.66 GiB at h12's micro-batch. The
    reference loop computes the same either way."""
    if backend == "auto":
        backend = "kernel" if q.is_cuda else "reference"
    if backend == "reference":
        if A_log is not None:
            g = gdn2_log_decay(g, A_log, dt_bias)
        return gdn2_reference(q, k, v, g, b, w)
    if not q.is_cuda:
        raise RuntimeError(
            f"attention.gdn2.backend=kernel runs on CUDA only, and the input is on "
            f"{q.device}; auto picks the reference loop there"
        )
    options = {"disable_recompute": not recompute}
    if A_log is not None:
        options.update(use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias)
    out, _ = _load_kernel()(q, k, v, g, b, w, use_qk_l2norm_in_kernel=True, **options)
    return out


_norm_gate = None

# fla's names for the output gates.
_FLA_ACTIVATIONS = {"silu": "swish", "sigmoid": "sigmoid"}


@torch.compiler.disable
def gdn2_norm_gate(out, gate, weight, eps, output_gate):
    """RMSNorm(out) * output_gate(gate) along the last dim, with the norm's weight and
    eps, in one of fla's Triton kernels each way (fla.modules.norm.fused_norm_gate),
    computed in fp32 and returned in out's dtype. CUDA only."""
    global _norm_gate
    if _norm_gate is None:
        _load_kernel()  # the same checks of fla
        from fla.modules.norm.fused_norm_gate import rms_norm_gated

        _norm_gate = rms_norm_gated
    return _norm_gate(
        out, gate, weight, None, activation=_FLA_ACTIVATIONS[output_gate], eps=eps
    )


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

    Four switches change how the layer runs, not what it computes. Together they took a
    compiled h12 layer, forward and backward, from 22.1 to 18.9 ms on one H100 (fla's
    kernel, LEM; documents/notes/gdn2_baseline_plan.md, "Raising pure GDN-2's MFU"):

    - `fused_in` (true): every projection of x, the five full ones and the first halves of
      the two low-rank ones, as one matmul over their weights stacked at each call. The
      parameters stay as they are, and so do checkpoints.
    - `decay_in_kernel` (true): the kernel computes the decay from W_f2 W_f1 x, A_log and
      dt_bias, instead of the layer handing it g.
    - `recompute` (false): whether the kernel's backward computes the tensors of its
      forward again. Kept, they cost 0.66 GiB per layer and micro-batch at h12, 7.9 GiB
      over 12 layers, and save the most time of the four.
    - `fused_norm_gate` (true): RMSNorm and the output gate in one of fla's kernels each
      way (`gdn2_norm_gate`).

    The last three act on the kernel path only: the reference loop computes the same
    function its own way.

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
        fused_in=True,
        decay_in_kernel=True,
        recompute=False,
        fused_norm_gate=True,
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
        for name, value in (
            ("fused_in", fused_in),
            ("decay_in_kernel", decay_in_kernel),
            ("recompute", recompute),
            ("fused_norm_gate", fused_norm_gate),
        ):
            if not isinstance(value, bool):
                raise ValueError(
                    f"attention.gdn2.{name}={value!r} must be true or false"
                )
        self.dmodel = dmodel
        self.head_dim = head_dim
        # Under the names the dense layers use, for code that reads a model's shape.
        self.q_heads = self.kv_heads = dmodel // head_dim
        self.conv_size = conv_size
        self.output_gate = output_gate
        self.backend = backend
        self.fused_in = fused_in
        self.decay_in_kernel = decay_in_kernel
        self.recompute = recompute
        self.fused_norm_gate = fused_norm_gate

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
        d, n = self.dmodel, self.head_dim
        heads = (batch, tokens, self.q_heads, n)

        if self.fused_in:
            stacked = torch.cat([layer.weight for layer in self._in_projections()])
            q, k, v, b, w, f1, g1 = F.linear(x, stacked).split((d,) * 5 + (n, n), -1)
            raw, gate = self.f_proj[1](f1), self.g_proj[1](g1)
        else:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
            b, w = self.b_proj(x), self.w_proj(x)
            raw, gate = self.f_proj(x), self.g_proj(x)
        decay = {}
        if self.decay_in_kernel:  # the recurrence turns raw into the decay
            g, decay = raw.reshape(heads), {
                "A_log": self.A_log,
                "dt_bias": self.dt_bias,
            }
        else:
            g = gdn2_log_decay(raw.reshape(heads), self.A_log, self.dt_bias)

        out = gdn2_recurrence(
            F.silu(self.q_conv(q)).reshape(heads),
            F.silu(self.k_conv(k)).reshape(heads),
            F.silu(self.v_conv(v)).reshape(heads),
            g,
            torch.sigmoid(b).reshape(heads),
            torch.sigmoid(w).reshape(heads),
            self.backend,
            recompute=self.recompute,
            **decay,
        )
        if self.fused_norm_gate and _uses_kernel(x, self.backend):
            y = gdn2_norm_gate(
                out,
                gate.reshape(heads),
                self.norm.weight,
                self.norm.eps,
                self.output_gate,
            )
            return self.o_proj(y.flatten(-2))
        gate = OUTPUT_GATES[self.output_gate](gate)
        return self.o_proj(self.norm(out).flatten(-2) * gate)

    def _in_projections(self):
        """The layers that read x, in the order `fused_in` stacks them."""
        return (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.b_proj,
            self.w_proj,
            self.f_proj[0],
            self.g_proj[0],
        )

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
            f"backend={self.backend}, fused_in={self.fused_in}, "
            f"decay_in_kernel={self.decay_in_kernel}, recompute={self.recompute}, "
            f"fused_norm_gate={self.fused_norm_gate}"
        )
