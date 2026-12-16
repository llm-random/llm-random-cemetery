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

import torch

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
