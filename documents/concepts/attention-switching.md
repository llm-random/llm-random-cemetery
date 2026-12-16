# Attention switching

**Status: established** (stage 2 of the pretraining reset, 2026-10-30). This project
pretrains the same H-balanced backbone with different attention types, alone or mixed
within one model. The registry and pattern logic live in `src/core/attention.py`;
`tests/test_attention_registry.py` pins all of it.

## Naming a type

The model config carries an `attention` mapping in `common`:

```yaml
common:
  attention:
    type: gqa          # the whole stack, unless mixed below
```

Registered types and their state:

| name | state | what it is |
|---|---|---|
| `gqa` | real | grouped-query attention, `kv_heads` from the config (H/2 in the H family) |
| `mha` | real | one kv head per query head (`kv_heads = q_heads`) |
| `mqa` | real | one shared kv head (`kv_heads = 1`) |
| `mla` | interface | multi-head latent attention (DeepSeek-style kv compression) |
| `mamba2` | interface | Mamba-2 state-space mixer; brings its own scan kernel |
| `gated_deltanet` | interface | gated DeltaNet linear attention, the first version of `gdn2`; chunked-scan kernel |
| `ame` | real | **attention memory embedding — this project's method** (`src/core/ame.py`) |
| `gdn2` | real, on branch `gdn2_baseline` | Gated DeltaNet-2, AME's sub-quadratic baseline: a recurrence in place of attention (`src/core/gdn2.py`, [below](#gdn-2)) |

`mha`/`mqa`/`gqa` are one `RoPEAttention` differing only in kv head count (`mha` is
bit-equal to `gqa` with `kv_heads = q_heads`). The interface types construct from a
config today — same constructor contract — and raise `NotImplementedError` at
forward, so configs naming them compose, instantiate and pattern-mix before the
implementations land.

## Mixing two types per layer

```yaml
common:
  attention:
    type: gqa
    mix:
      type: ame
      layers: every_4th   # every_2nd | every_4th | all | [3, 7, 11]
```

Convention: `every_Nth` selects the 0-based indices `i` with `(i + 1) % N == 0`
(layers 3, 7, 11, 15 for N=4 on H=16), so **layer 0 is never silently replaced**.
`all` turns the whole stack into `mix.type`; an explicit list is 0-based, and
out-of-range, duplicate or unknown patterns fail at build time with the offender
named.

## Per-type options

A type may take an options block named after it, applied wherever that type is built
-- as the base type or through `mix`:

```yaml
common:
  attention:
    type: ame
    ame:
      shift: true
      pin_alpha: false     # the Stage-0 ablation arms
      sink: true
```

`build_attention` checks the keys against the type's own option list and names the
offender, so a typo in a sweep fails at build time rather than reaching the model.

Only a type listed in `_TYPE_OPTIONS` takes a block: `ame`, `gqa` and `gdn2`. A block
named after any other registered type (`{type: mha, mha: {...}}`, or one aimed at a
still-planned type) is a build error, not a silent no-op: the builders for those types
filter their keyword arguments down to the shared set, so an options block would
otherwise be accepted, validated and then dropped.

## GDN-2

```yaml
common:
  attention:
    type: gdn2
    gdn2:                  # every key is optional; these are the defaults
      head_dim: 128        # dmodel / kv_heads; there are dmodel / head_dim heads
      conv_size: 4         # tokens seen by the filter on queries, keys and values
      output_gate: silu    # or sigmoid
      backend: auto        # kernel on a GPU, reference elsewhere
```

The recurrence has two paths with the same arguments:

- `kernel`: fla-core's Triton kernel, on a GPU only. fla-core is not in our environment:
  `scripts/gdn2_pylib.sh <dir>` builds its folder, and the job puts it on `PYTHONPATH`. The
  first call of every process compiles for about two minutes.
- `reference`: a loop over tokens in PyTorch. It runs anywhere, and the kernel is tested
  against it.

A GDN-2 layer has no QK-norm or KV-shift switch: it normalizes queries and keys itself and
mixes neighbouring tokens with its filters. So the stack-wide `qk_norm` and `shift` are build
errors on a stack with a GDN-2 layer. In a hybrid they go in the other type's block:

```yaml
common:
  attention:
    type: gdn2
    mix: {type: gqa, layers: every_4th}
    gqa: {qk_norm: true, shift: true}
```

The decisions, the matched feed-forward widths and the measurements are in
[gdn2_baseline_plan.md](../notes/gdn2_baseline_plan.md); the configs are `configs/gdn2/`.

## Adding a real implementation

1. Write the module with the shared constructor contract:
   `(dmodel, q_heads, kv_heads, seq_len, rope_base, rope_scale_freqs, init_scale)`.
   Input and output are `(batch, seq, dmodel)`. Every builder is called with the same
   keyword set, so a type needing extra context (`ame`: `vocab_size`, its options
   block) does not change the call site -- it keeps what it uses and drops the rest.
2. Point the type's entry in `ATTENTION_TYPES` at its builder (for the current
   stubs: replace the `_PlannedAttention` subclass).
3. Declare what the cost model cannot guess: `attention_score_flops_per_token(seq_len)`
   if the type does score work, and `non_matmul_parameters` for any 2-D parameter that
   is not a matmul weight. `src/core/mfu.py` reads both; a type that declares neither
   is charged `6*P` on its 2-D weights and zero score FLOPs.
4. If the layer needs more than the residual stream -- `ame` needs the token ids --
   declare `wants_token_ids = True` and take them as a second forward argument.
   `Residual` resolves the flag once at construction and no other type is affected.
5. The registry tests pick the type up automatically; add type-specific tests for
   the math. New kernel dependencies go through the deliberate pixi lock re-solve
   (pixi ≤0.67 keeps the lock at v6 — see the reset log).
