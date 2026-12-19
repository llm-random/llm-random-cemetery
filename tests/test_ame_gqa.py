"""AME with grouped heads: `attention.ame.gqa` groups the keys and the values by the
dense GQA's rule, `attention.ame.gqka` the values alone (src/core/ame.py, "Grouped
heads"; documents/notes/ame_implementation.md).

With either option W_V writes the config's kv_heads value heads, each read by
q_heads / kv_heads query heads, so what decoding caches per token is half of the
MHA-shaped layer's. Under `gqa` the K bank has kv_heads heads too; under `gqka` every
query head keeps a key slice of its own. What can go wrong without failing loudly:

- the wrong grouping (head h reading head h % kv_heads where the dense model
  reads h // (q_heads / kv_heads)): it trains, and it is another model;
- one layout run as the other, with the keys grouped under `gqka` or not under `gqa`;
- a step taken on the copied heads instead of on each side's own, or the norm moved
  behind the mix: no shape changes, and the score table is gone;
- the default drifting: every AME run and checkpoint so far is MHA-shaped, and
  off must stay that model bit for bit;
- the banks' hand-managed path assuming two banks of one width, which is covered
  in tests/test_memory_parallel.py.
"""

import os

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.errors import InstantiationException
from hydra.utils import instantiate
from omegaconf import OmegaConf

import resolver  # noqa: F401  (registers the eval resolver the configs use)
from src.core.ame import AMEAttention
from src.core.attention import build_attention
from src.core.mfu import model_flops_per_token
from src.core.model import RoPEAttention
from src.definitions import check_point, job_gpu_count

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VOCAB = 64
# Four query heads and kv_heads = 2: query head h reads a grouped side's head h // 2.
DIMS = dict(dmodel=32, q_heads=4, kv_heads=2, seq_len=10)
# The grouped layouts -> (key heads, value heads) under DIMS.
LAYOUTS = {"gqa": (2, 2), "gqka": (4, 2)}
layouts = pytest.mark.parametrize("layout", LAYOUTS)
# The compile test runs dynamo and AOTAutograd with eager kernels, for the reason
# tests/test_ame_gates.py gives: inductor's CPU backward of the reference path
# corrupts the heap on torch 2.7.1.
CPU_COMPILE_BACKEND = "aot_eager"


def _layer(seed=0, **options):
    torch.manual_seed(seed)
    options.setdefault("backend", "reference")
    return AMEAttention(**DIMS, vocab_size=VOCAB, **options)


def _grouped(layout, seed=0, **options):
    """A grouped layer with every constant-initialized parameter moved off its
    init: the sinks and B3's base vectors start at zero and B1's trust logits
    at one value, and a test that compares two forwards must not pass on
    parameters that do nothing."""
    layer = _layer(seed, **{layout: True}, **options)
    generator = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        for name in ("k_sink", "v_sink", "q_base", "k_base"):
            parameter = getattr(layer, name, None)
            if parameter is not None:
                parameter.copy_(torch.randn(parameter.shape, generator=generator))
        layer.tau.mul_(1 + 0.2 * torch.rand(layer.tau.shape, generator=generator))
        if layer.bank_gate == "confidence":
            for bank, heads in ((layer.q_bank, 4), (layer.k_bank, LAYOUTS[layout][0])):
                trust = bank.weight[:, -heads:]
                trust.copy_(torch.randn(trust.shape, generator=generator))
    return layer


def _batch(batch=2, seed=1, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    token_ids = torch.randint(0, VOCAB, (batch, DIMS["seq_len"]), generator=generator)
    x = torch.randn(batch, DIMS["seq_len"], DIMS["dmodel"], generator=generator)
    return x.to(dtype), token_ids


# ---------------------------------------------------------------------------
# The shapes: a head count per side, the dense GQA layer's where the side is grouped.


@layouts
def test_every_parameter_has_the_head_count_of_its_side(layout):
    k_heads, v_heads = LAYOUTS[layout]
    layer = _layer(**{layout: True})
    dhead = layer.dhead
    assert dhead == 8
    assert (layer.q_heads, layer.k_heads, layer.v_heads) == (4, k_heads, v_heads)
    assert layer.kv_heads == v_heads, "kv_heads is what decoding caches: the values"
    shapes = {name: tuple(p.shape) for name, p in layer.named_parameters()}
    assert shapes == {
        "tau": (4,),
        "alpha": (k_heads, 2),
        "beta": (v_heads, 2),
        "k_sink": (k_heads, dhead),
        "v_sink": (v_heads, dhead),
        "q_bank.weight": (VOCAB, 4 * dhead),
        "k_bank.weight": (VOCAB, k_heads * dhead),
        "v_proj.weight": (v_heads * dhead, 32),
        "o_proj.weight": (32, 4 * dhead),
    }
    assert layer.slopes.shape == (4,)


@layouts
@pytest.mark.parametrize("bank_gate", ["confidence", "backoff", "context", "stem"])
def test_a_bank_gate_follows_the_side_it_sits_on(bank_gate, layout):
    """B1's trust logits and B3's base vector are one per head of their side.
    B2 and ST gate the query alone."""
    k_heads, _ = LAYOUTS[layout]
    expected = {
        "confidence": {
            "q_bank.weight": (VOCAB, 4 * 8 + 4),
            "k_bank.weight": (VOCAB, k_heads * 8 + k_heads),
        },
        "backoff": {"q_base": (4, 8), "k_base": (k_heads, 8)},
        "context": {"gate.weight": (4, 32), "gate.bias": (4,)},
        "stem": {"gate.weight": (32, 32)},
    }[bank_gate]
    layer = _layer(bank_gate=bank_gate, **{layout: True})
    shapes = {name: tuple(p.shape) for name, p in layer.named_parameters()}
    assert {name: shapes[name] for name in expected} == expected
    # The readout covers every head of the gate's side: a wrong count would drop
    # B1's key side without an error.
    readout = {
        "confidence": "trust_k/mean",
        "backoff": f"base_k_norm/h{k_heads - 1}",
        "context": "gate_bias/mean",
        "stem": "gate_weight/rms",
    }[bank_gate]
    assert readout in layer.instrumentation(_batch()[1])


@layouts
def test_a_grouped_layer_has_the_dense_gqa_layers_head_counts_and_kv_shapes(layout):
    """`follows the same rule as dense`: built by the registry from one set of
    dimensions, the two layers agree in every shape the kv heads decide. Under
    `gqka` the keys' are not among them: the K bank is as wide as the Q bank."""
    dims = dict(n_blocks=1, dmodel=96, q_heads=6, kv_heads=3, seq_len=8, init_scale=1)
    ame = build_attention(
        0, attention={"type": "ame", "ame": {layout: True}}, vocab_size=VOCAB, **dims
    )
    dense = build_attention(
        0, attention={"type": "gqa", "qk_norm": True, "shift": True}, **dims
    )
    assert isinstance(ame, AMEAttention) and isinstance(dense, RoPEAttention)
    assert (ame.q_heads, ame.kv_heads) == (dense.q_heads, dense.kv_heads) == (6, 3)
    assert ame.dhead == dense.dhead == 16
    assert ame.q_bank.weight.shape[1] == dense.q_proj.weight.shape[0] == 96
    shared = ["v_proj.weight", "o_proj.weight", "beta", "tau"]
    if layout == "gqa":
        # AME's K bank holds what dense's W_K writes: kv_heads * dhead per token.
        assert ame.k_bank.weight.shape[1] == dense.k_proj.weight.shape[0] == 48
        shared.append("alpha")
    else:
        assert ame.k_bank.weight.shape == ame.q_bank.weight.shape
        assert ame.alpha.shape == (6, 2)
    for name in shared:
        assert ame.get_parameter(name).shape == dense.get_parameter(name).shape, name


# ---------------------------------------------------------------------------
# The grouped forward is the rule, and nothing else.


def _spec_forward(layer, layout, x, token_ids):
    """The grouped forward, one query head at a time, from the rule: query head
    h reads value head g = h // 2, and key head g under `gqa` or its own key head
    h under `gqka`; the K rows are normalized and mixed per key head, the values
    mixed per value head.

    Naive on purpose, like tests/test_ame.py's `_spec_forward`: a loop over the
    heads, a materialized mask, an explicit sink column. It shares no code with
    src/core/ame.py.
    """
    batch, seq_len = token_ids.shape
    heads, dhead = DIMS["q_heads"], layer.dhead
    k_heads, v_heads = LAYOUTS[layout]

    def shift1(z):  # [B, n, d]: position j takes j - 1, position 0 takes zero
        shifted = torch.zeros_like(z)
        shifted[:, 1:] = z[:, :-1]
        return shifted

    q_rows = layer.q_bank.weight[token_ids].view(batch, seq_len, heads, dhead)
    k_rows = layer.k_bank.weight[token_ids].view(batch, seq_len, k_heads, dhead)
    q_rows = q_rows / q_rows.norm(dim=-1, keepdim=True)
    k_rows = k_rows / k_rows.norm(dim=-1, keepdim=True)
    values = (x @ layer.v_proj.weight.T).view(batch, seq_len, v_heads, dhead)

    i = torch.arange(seq_len).view(-1, 1)
    j = torch.arange(seq_len).view(1, -1)
    reads = []
    for h in range(heads):
        g = h // 2
        a = g if layout == "gqa" else h
        k = layer.alpha[a, 0] * k_rows[:, :, a] + layer.alpha[a, 1] * shift1(
            k_rows[:, :, a]
        )
        v = layer.beta[g, 0] * values[:, :, g] + layer.beta[g, 1] * shift1(
            values[:, :, g]
        )
        q = layer.tau[h] * q_rows[:, :, h]
        scores = q @ k.transpose(1, 2) - layer.slopes[h] * (i - j)
        scores = scores.masked_fill(j > i, float("-inf"))
        if layer.use_sink:
            # Column 0: the key head's sink key, no distance, visible to all.
            scores = torch.cat([(q @ layer.k_sink[a]).unsqueeze(-1), scores], dim=-1)
            v = torch.cat([layer.v_sink[g].expand(batch, 1, dhead), v], dim=1)
        reads.append(scores.softmax(dim=-1) @ v)
    read = torch.stack(reads, dim=2).reshape(batch, seq_len, heads * dhead)
    return read @ layer.o_proj.weight.T


@layouts
@pytest.mark.parametrize("backend", ["reference", "flex"])
@pytest.mark.parametrize("sink", [False, True])
def test_the_grouped_forward_matches_a_literal_transcription_of_the_rule(
    sink, backend, layout
):
    layer = _grouped(layout, sink=sink, backend=backend)
    x, token_ids = _batch()
    torch.testing.assert_close(
        layer(x, token_ids),
        _spec_forward(layer, layout, x, token_ids),
        rtol=1e-5,
        atol=1e-6,
    )


@layouts
def test_which_query_heads_read_a_key_head_and_a_value_head(layout):
    """The one difference between the layouts, read off the outputs. W_O is the
    identity here, so output channels 8h to 8h + 7 are query head h's read. A
    value head serves the two query heads of its group in both layouts; a key
    head serves both of them under `gqa` and a single one under `gqka`."""
    layer = _grouped(layout)
    x, token_ids = _batch()
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        layer.o_proj.weight.copy_(torch.eye(32))

    @torch.no_grad()
    def readers(head):
        """Which query heads' reads move when this slice of a parameter does."""
        before = layer(x, token_ids).split(8, dim=-1)
        head += torch.randn(head.shape, generator=generator)
        after = layer(x, token_ids).split(8, dim=-1)
        return [not torch.equal(a, b) for a, b in zip(before, after)]

    assert readers(layer.v_proj.weight.data[8:16]) == [False, False, True, True]
    assert (
        readers(layer.k_bank.weight.data[:, 8:16])
        == {
            "gqa": [False, False, True, True],  # key head 1 is the second group's
            "gqka": [False, True, False, False],  # key head 1 is query head 1's
        }[layout]
    )


def _tied_mha_shaped(grouped, layout):
    """The MHA-shaped layer that computes `grouped`'s function: the same
    parameters, with each grouped head's copied to the query heads that read it."""
    heads, dhead = grouped.q_heads, grouped.dhead
    k_heads, v_heads = LAYOUTS[layout]
    layer = _layer(
        bank_gate=grouped.bank_gate,
        read_gate=grouped.read_gate,
        output_gate=grouped.output_gate,
        gate_activation=grouped.gate_activation,
        sink=grouped.use_sink,
        backend=grouped.backend,
    )
    assert layer.k_heads == layer.v_heads == heads

    def copied(tensor, own_heads, dim=0):
        return tensor.repeat_interleave(heads // own_heads, dim=dim)

    state = {}
    for name, value in grouped.state_dict().items():
        if name == "k_bank.weight":
            # The rows per key head, then (B1 only) one trust logit per key head.
            rows, trust = value[:, : k_heads * dhead], value[:, k_heads * dhead :]
            rows = copied(rows.reshape(-1, k_heads, dhead), k_heads, dim=1).flatten(1)
            value = torch.cat([rows, copied(trust, k_heads, dim=1)], dim=1)
        elif name == "v_proj.weight":
            value = copied(value.reshape(v_heads, dhead, -1), v_heads).flatten(0, 1)
        elif name in ("alpha", "k_sink", "k_base"):
            value = copied(value, k_heads)
        elif name in ("beta", "v_sink"):
            value = copied(value, v_heads)
        state[name] = value
    layer.load_state_dict(state)
    return layer.to(grouped.tau.dtype)


@layouts
@pytest.mark.parametrize("backend", ["reference", "flex"])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"sink": False},
        {"bank_gate": "confidence"},
        {"bank_gate": "backoff"},
        {"bank_gate": "context"},
        {"bank_gate": "stem"},
        {"read_gate": "elementwise", "gate_activation": "sigmoid"},
        {"read_gate": "headwise", "output_gate": "elementwise"},
    ],
    ids=lambda options: ",".join(f"{k}={v}" for k, v in options.items()) or "plain",
)
def test_a_grouped_layer_is_the_mha_shaped_layer_with_its_grouped_heads_tied(
    options, backend, layout
):
    """Grouping adds no mechanism: it ties, within each group of query heads,
    the value head with its shift coefficients and sink value, and under `gqa`
    the K-bank slice with its own too. So the MHA-shaped layer loaded with the
    copied parameters is the same function -- under every bank gate and
    attention gate, on both kernels."""
    grouped = _grouped(layout, backend=backend, **options).double()
    tied = _tied_mha_shaped(grouped, layout)
    x, token_ids = _batch(dtype=torch.float64)
    out = grouped(x, token_ids)
    torch.testing.assert_close(out, tied(x, token_ids), rtol=1e-9, atol=1e-11)
    if not grouped.scores_read_hidden_state:
        torch.testing.assert_close(
            grouped.score_matrix(token_ids),
            tied.score_matrix(token_ids),
            rtol=1e-9,
            atol=1e-11,
        )
    # And it is not the same function by accident of an unused key side.
    with torch.no_grad():
        grouped.k_bank.weight[:, : grouped.dhead] += 1.0
    assert not torch.allclose(grouped(x, token_ids), out)


@layouts
def test_gradients_reach_every_part_of_a_grouped_layer(layout):
    layer = _grouped(layout)
    x, token_ids = _batch()
    layer(x, token_ids).sum().backward()
    missing = [name for name, p in layer.named_parameters() if p.grad is None]
    assert missing == []
    touched = token_ids.unique()
    for bank in (layer.q_bank, layer.k_bank):
        rows = bank.weight.grad.abs().sum(dim=-1)
        assert (rows[touched] > 0).all(), "every id in the batch moves its bank row"
        untouched = [i for i in range(VOCAB) if i not in set(touched.tolist())]
        assert rows[untouched].abs().max() == 0, "and no id outside the batch does"
    # Every head's coefficients and sinks are trained, not only the first's.
    for name in ("alpha", "beta", "k_sink", "v_sink"):
        per_head = getattr(layer, name).grad.abs().sum(dim=-1)
        assert (per_head > 0).all(), name


# ---------------------------------------------------------------------------
# Scores stay a function of (ids, distance): the method, with grouped heads.


@layouts
def test_a_grouped_score_is_two_entries_of_one_row_of_its_table(layout):
    """The decode-time property, as in tests/test_ame.py, with the table of the
    key head k that query head h reads: T_h[a, b] = norm(E_Q^h[a]) . norm(E_K^k[b])
    and s_ij = tau_h * (a1_k * T_h[t_i, t_j] + a2_k * T_h[t_i, t_{j-1}]). One
    table per query head in both layouts; the norm is on the bank rows, before
    the mix."""
    layer = _grouped(layout, slopes=[0.0] * DIMS["q_heads"], sink=False)
    seq_len, dhead = DIMS["seq_len"], layer.dhead
    token_ids = torch.randint(0, VOCAB, (1, seq_len))
    scores = layer.score_matrix(token_ids)[0]

    rows_q = torch.nn.functional.normalize(
        layer.q_bank.weight[token_ids[0]].view(seq_len, 4, dhead), dim=-1
    )
    rows_k = torch.nn.functional.normalize(
        layer.k_bank.weight[token_ids[0]].view(seq_len, -1, dhead), dim=-1
    )
    # The key head each query head reads.
    key_head = torch.tensor([0, 0, 1, 1] if layout == "gqa" else [0, 1, 2, 3])
    table = torch.einsum("ihd,jhd->hij", rows_q, rows_k[:, key_head])

    a1 = layer.alpha[key_head, 0].view(-1, 1, 1)
    a2 = layer.alpha[key_head, 1].view(-1, 1, 1)
    shifted = torch.zeros_like(table)
    shifted[:, :, 1:] = table[:, :, :-1]
    expected = layer.tau.view(-1, 1, 1) * (a1 * table + a2 * shifted)

    causal = torch.arange(seq_len).view(-1, 1) >= torch.arange(seq_len).view(1, -1)
    torch.testing.assert_close(
        scores[:, causal], expected[:, causal], rtol=1e-5, atol=1e-5
    )
    # The two query heads of a group are two tables, also under `gqa`, where
    # they read one key slice: their Q-bank slices differ.
    assert not torch.allclose(scores[0][causal], scores[1][causal])


def test_under_gqka_the_scores_are_the_mha_shaped_layers_own():
    """`gqka` groups the values and nothing the scores are made of, so with the
    same banks, temperatures, shift and sink keys the score matrix is the
    standard layer's bit for bit. The score tables are its tables."""
    layer = _grouped("gqka")
    _, token_ids = _batch()
    standard = _tied_mha_shaped(layer, "gqka")
    for name in ("q_bank.weight", "k_bank.weight", "alpha", "k_sink", "tau"):
        assert torch.equal(layer.get_parameter(name), standard.get_parameter(name))
    assert torch.equal(layer.score_matrix(token_ids), standard.score_matrix(token_ids))


@layouts
def test_grouped_scores_ignore_the_hidden_state_and_the_row_norms(layout):
    layer = _grouped(layout)
    x, token_ids = _batch()
    before = layer.score_matrix(token_ids)
    other_x, _ = _batch(seed=99)
    assert not torch.allclose(layer(x, token_ids), layer(other_x, token_ids))
    with torch.no_grad():
        layer.k_bank.weight[int(token_ids[0, 0])] *= 7.5
        layer.q_bank.weight[int(token_ids[0, 1])] *= 0.3
    torch.testing.assert_close(
        before, layer.score_matrix(token_ids), rtol=1e-5, atol=1e-6
    )


# ---------------------------------------------------------------------------
# Off is the MHA-shaped layer. (That the default model still initializes and
# runs as before is pinned by hash in tests/test_ame_gates.py.)


def _same_layer(a, b):
    state_a, state_b = a.state_dict(), b.state_dict()
    assert list(state_a) == list(state_b)
    for name in state_a:
        assert torch.equal(state_a[name], state_b[name]), name
    x, token_ids = _batch()
    for backend in ("reference", "flex"):
        a.backend = b.backend = backend
        assert torch.equal(a(x, token_ids), b(x, token_ids)), backend


def test_off_the_layer_is_mha_shaped_and_ignores_kv_heads():
    default = _layer(seed=3)  # built with kv_heads = 2
    assert not default.gqa and not default.gqka
    assert (default.k_heads, default.v_heads, default.kv_heads) == (4, 4, 4)
    torch.manual_seed(3)
    mha = AMEAttention(
        dmodel=32,
        q_heads=4,
        kv_heads=4,
        seq_len=10,
        vocab_size=VOCAB,
        gqa=False,
        gqka=False,
    )
    _same_layer(default, mha)


@layouts
def test_grouping_by_one_is_the_mha_shaped_layer_bit_for_bit(layout):
    """kv_heads == q_heads is a group size of one: no copy, and the same draws."""
    default = _layer(seed=3)
    torch.manual_seed(3)
    one = AMEAttention(
        dmodel=32,
        q_heads=4,
        kv_heads=4,
        seq_len=10,
        vocab_size=VOCAB,
        **{layout: True},
    )
    assert getattr(one, layout) and (one.k_heads, one.v_heads) == (4, 4)
    _same_layer(default, one)


@layouts
@pytest.mark.parametrize("kv_heads", [3, 0, None, 8])
def test_a_grouped_layer_needs_kv_heads_to_divide_q_heads(kv_heads, layout):
    arguments = dict(dmodel=32, q_heads=4, seq_len=10, vocab_size=VOCAB)
    message = f"ame {layout} needs q_heads % kv_heads == 0"
    with pytest.raises(ValueError, match=message):
        AMEAttention(kv_heads=kv_heads, **{layout: True}, **arguments)
    # Off, the same value is not looked at.
    assert AMEAttention(kv_heads=kv_heads, **arguments).kv_heads == 4


def test_gqa_and_gqka_are_one_choice():
    """Both on is an error that names the two, not a silent win for either: a
    config that inherits one and sets the other has to turn the first off."""
    with pytest.raises(ValueError, match="ame takes one of gqa and gqka"):
        _layer(gqa=True, gqka=True)
    with pytest.raises(InstantiationException, match="ame takes one of gqa and gqka"):
        _h4(["+common.attention.ame={gqa: true, gqka: true}"])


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


@layouts
def test_the_option_reaches_every_layer_and_the_stack_trains(layout):
    """h4 has 4 query heads and common.kv_heads = 2."""
    k_heads, v_heads = LAYOUTS[layout]
    model = _h4([f"+common.attention.ame={{{layout}: true}}"])
    layers = _ame_layers(model)
    assert len(layers) == 4
    for layer in layers:
        assert getattr(layer, layout)
        assert (layer.q_heads, layer.k_heads, layer.v_heads) == (4, k_heads, v_heads)
        assert layer.k_bank.weight.shape == (96, k_heads * 64)
        assert layer.v_proj.weight.shape == (v_heads * 64, 256)
    assert {m.kv_heads for m in _ame_layers(_h4())} == {4}, "off, AME is MHA-shaped"

    ids = torch.randint(0, 96, (2, 16))
    loss = torch.nn.functional.cross_entropy(model(ids).flatten(0, -2), ids.reshape(-1))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.parameters())


@layouts
def test_a_grouped_ame_layer_mixes_with_dense_gqa_layers(layout):
    model = _h4(
        [
            f"+common.attention.ame={{{layout}: true}}",
            "+common.attention.mix={type: gqa, layers: every_2nd}",
        ]
    )
    layers = [block.attention_layer.layer for block in model.encoder.blocks]
    assert [type(layer).__name__ for layer in layers] == [
        "AMEAttention",
        "RoPEAttention",
    ] * 2
    assert {layer.kv_heads for layer in layers} == {2}
    ids = torch.randint(0, 96, (2, 16))
    model(ids).sum().backward()
    assert all(p.grad is not None for p in model.parameters())


@layouts
def test_the_mfu_count_drops_by_exactly_the_value_weights_grouping_removes(layout):
    """W_V loses (H - kv_heads) * dhead rows per layer and is a matmul weight;
    the K bank is a lookup, and the per-head scalars and sinks are not matmul
    weights. The score term is unchanged: the kernel still runs H heads."""
    plain = _h4(device="meta")
    grouped = _h4([f"+common.attention.ame={{{layout}: true}}"], device="meta")
    removed = 4 * (4 - 2) * 64 * 256
    assert (
        sum(m.v_proj.weight.numel() for m in _ame_layers(plain))
        - sum(m.v_proj.weight.numel() for m in _ame_layers(grouped))
        == removed
    )
    assert (
        model_flops_per_token(plain, 16) - model_flops_per_token(grouped, 16)
        == 6 * removed
    )
    for a, b in zip(_ame_layers(plain), _ame_layers(grouped)):
        assert a.attention_score_flops_per_token(16) == (
            b.attention_score_flops_per_token(16)
        )


@layouts
def test_a_grouped_layer_compiles_to_one_graph(layout):
    """The copy to the query heads and the sink's are traced like the rest:
    fullgraph=True fails on any graph break."""
    torch._dynamo.reset()
    layer = _grouped(layout)
    x, token_ids = _batch()
    eager = layer(x, token_ids)
    compiled = torch.compile(layer, fullgraph=True, backend=CPU_COMPILE_BACKEND)(
        x, token_ids
    )
    torch.testing.assert_close(compiled, eager, rtol=1e-5, atol=1e-6)
    compiled.sum().backward()
    assert all(p.grad is not None for p in layer.parameters())


@layouts
@pytest.mark.parametrize("backend", ["reference", "flex"])
def test_a_grouped_layer_runs_under_bf16_autocast(backend, layout):
    layer = _grouped(layout, backend=backend)
    x, token_ids = _batch()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = layer(x, token_ids)
    assert out.dtype is torch.bfloat16
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# The shipped configs (configs/ame_kv/): the standard AME model, grouped, with
# the feed-forward widened by what W_V lost.

# One per layout and size, ame_<layout>_<size>, each a copy of standard/ame_<size>.
SIZES = ("h12", "h16", "h20", "h16_4gpu", "h20_4gpu")
# H -> (dff, active parameters against the ungated dense model of that H, recipe
# v3's, per layout; since recipe v6, 2026-12-19, the standard dense config has the
# read gate, paid for with its own FF, and _ungated_dense takes it out again for
# the comparison). W_V has dmodel^2 / 2 fewer weights per layer in both, dmodel / 6 of
# SwiGLU width (3 * dmodel * dmodel / 6), which the FF takes back: v5's 256H plus
# dmodel / 6 is 32 * (25H / 3), rounded to a multiple of 32 as every AME dff is.
# Exact at h12; 25H / 3 is not an integer at h16 and h20, where the nearest
# multiple of 32 leaves the residual below. `gqka` reads a whole key row per
# layer and keeps H key-side scalars and sinks, 65H more numbers than `gqa`.
MATCHED = {
    12: (3200, {"gqa": 23_040, "gqka": 32_400}),
    16: (4256, {"gqa": -483_328, "gqka": -466_688}),
    20: (5344, {"gqa": 883_200, "gqka": 909_200}),
}
RUN_NAMES = {
    "infrastructure.slurm.job-name",
    "infrastructure.metric_logger.name",
    "infrastructure.metric_logger.tags",
}


def _compose(directory, name, overrides=()):
    """A config composed from its own directory, as `--config-path
    configs/<directory>` composes it."""
    with initialize_config_dir(
        version_base=None, config_dir=os.path.join(REPO_ROOT, "configs", directory)
    ):
        return compose(config_name=name, overrides=list(overrides))


def _ungated_dense(h):
    """Overrides that make configs/standard/dense_h<h> the dense model of recipe v3:
    no read gate, and the FF at h_balanced's width, 256H."""
    return [f"common.dff={256 * h}", "common.attention.gqa=null"]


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


def _active_parameters(model):
    """Parameters a token's forward uses: a bank counts the one row it reads."""
    banks = {
        id(p)
        for layer in _ame_layers(model)
        for p in (layer.q_bank.weight, layer.k_bank.weight)
    }
    return sum(p.shape[-1] if id(p) in banks else p.numel() for p in model.parameters())


def _containers(*configs):
    """(directory, name) pairs -> the composed, unresolved containers."""
    return [OmegaConf.to_container(_compose(*c), resolve=False) for c in configs]


@layouts
@pytest.mark.parametrize("size", SIZES)
def test_a_grouped_config_is_its_standard_config_but_for_the_option_and_dff(
    size, layout
):
    """Composed, unresolved: the model, the trainer, the data and the cluster are
    the standard's. Only the option, the FF width and the run's names differ."""
    cfg = _compose("ame_kv", f"ame_{layout}_{size}")
    a, b = _containers(("ame_kv", f"ame_{layout}_{size}"), ("standard", f"ame_{size}"))
    options = dict(a["common"]["attention"]["ame"])
    # The gqka configs are the gqa ones with the switch moved, so they say both.
    switches = {name: options[name] for name in LAYOUTS if name in options}
    assert switches == (
        {"gqa": True} if layout == "gqa" else {"gqa": False, "gqka": True}
    )
    assert set(_differences(a, b)) == RUN_NAMES | {"common.dff"} | {
        f"common.attention.ame.{name}" for name in switches
    }
    assert a["common"]["dff"] == MATCHED[cfg.common.h][0]
    names, tags_a, tags_b = (
        a["infrastructure"]["slurm"]["job-name"],
        a["infrastructure"]["metric_logger"]["tags"],
        b["infrastructure"]["metric_logger"]["tags"],
    )
    assert names.startswith(f"kv_ame_{layout}_h")
    assert a["infrastructure"]["metric_logger"]["name"].startswith(f"kv_ame_{layout}_h")
    assert [t for t in tags_a if t not in ("ame_kv", layout)] == [
        t for t in tags_b if t != "standard"
    ]
    assert {"ame_kv", layout} < set(tags_a)
    assert job_gpu_count(cfg) == (4 if size.endswith("_4gpu") else 1)
    check_point(a)  # run_exp's check


@pytest.mark.parametrize("size", SIZES)
def test_the_two_layouts_run_the_same_config(size):
    """What a gqa run and a gqka run of one size compare is the key heads alone."""
    a, b = _containers(("ame_kv", f"ame_gqa_{size}"), ("ame_kv", f"ame_gqka_{size}"))
    assert set(_differences(a, b)) == RUN_NAMES | {
        "common.attention.ame.gqa",
        "common.attention.ame.gqka",
    }


@layouts
@pytest.mark.parametrize("h", sorted(MATCHED))
def test_a_grouped_config_keeps_the_dense_models_parameters_and_flops(h, layout):
    dff, difference = MATCHED[h][0], MATCHED[h][1][layout]
    cfg = _compose("ame_kv", f"ame_{layout}_h{h}")
    assert cfg.common.dff == dff == 32 * round((27 - 2 * 1) * h / 3)
    grouped = _meta_model(cfg)
    dense = _meta_model(_compose("standard", f"dense_h{h}", _ungated_dense(h)))
    layers = _ame_layers(grouped)
    assert len(layers) == h
    assert {(m.q_heads, m.k_heads, m.v_heads, m.read_gate) for m in layers} == {
        (h, h // 2 if layout == "gqa" else h, h // 2, "elementwise")
    }

    dense_active = _active_parameters(dense)
    assert _active_parameters(grouped) - dense_active == difference
    assert abs(difference) / dense_active < 0.0015
    seq_len = cfg.common.sequence_length - 1
    flops = model_flops_per_token(grouped, seq_len) / model_flops_per_token(
        dense, seq_len
    )
    assert abs(flops - 1) < 0.0015

    # No multiple of 32 is closer, and without the wider FF the grouped model
    # would be 1.9% (h12) to 2.6% (h20) short of dense.
    for other in (dff - 32, dff + 32):
        neighbour = _meta_model(
            _compose("ame_kv", f"ame_{layout}_h{h}", [f"common.dff={other}"])
        )
        assert abs(_active_parameters(neighbour) - dense_active) > abs(difference)
    unmatched = _meta_model(
        _compose("standard", f"ame_h{h}", [f"++common.attention.ame.{layout}=true"])
    )
    assert -0.027 < _active_parameters(unmatched) / dense_active - 1 < -0.019


@layouts
@pytest.mark.parametrize("h", sorted(MATCHED))
def test_a_grouped_model_caches_half_of_what_dense_and_standard_ame_cache(h, layout):
    """Per token and layer: dense GQA caches its keys and its values, kv_heads *
    dhead numbers each; AME caches no keys (a score is read from the table) and
    its mixed values, W_V's output. Grouped, that is kv_heads * dhead numbers:
    half of the dense model's cache and half of the standard AME's."""
    grouped = _meta_model(_compose("ame_kv", f"ame_{layout}_h{h}"))
    standard = _meta_model(_compose("standard", f"ame_h{h}"))
    dense = _meta_model(_compose("standard", f"dense_h{h}"))

    def cached(model):
        total = 0
        for module in model.modules():
            if isinstance(module, AMEAttention):
                total += module.v_proj.out_features
            elif isinstance(module, RoPEAttention):
                total += module.k_proj.out_features + module.v_proj.out_features
        return total

    assert cached(grouped) == h * (h // 2) * 64  # 64 H^2 bytes per token in bf16
    assert cached(standard) == cached(dense) == 2 * cached(grouped)
    # The Q bank is the standard model's. So is the K bank under `gqka`; under
    # `gqa` it is half as wide.
    for a, b in zip(_ame_layers(grouped), _ame_layers(standard)):
        assert a.q_bank.weight.shape == b.q_bank.weight.shape
        widths = a.k_bank.weight.shape[1], b.k_bank.weight.shape[1]
        assert widths == (h * 64 // (2 if layout == "gqa" else 1), h * 64)


# ---------------------------------------------------------------------------
# CUDA: the compiled flex kernel is the production path, and CPU cannot lower it
# with a backward (tests/test_ame.py).


@layouts
@pytest.mark.gpu
def test_on_cuda_a_grouped_layer_compiles_trains_and_matches_the_reference(layout):
    torch.manual_seed(0)
    layer = AMEAttention(
        dmodel=256,
        q_heads=4,
        kv_heads=2,
        seq_len=64,
        vocab_size=VOCAB,
        **{layout: True},
    ).cuda()
    assert layer.dhead == 64, "GPU tests must run at the production head width"
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name in ("k_sink", "v_sink"):
            sink = getattr(layer, name)
            sink.copy_(torch.randn(sink.shape, generator=generator))
    token_ids = torch.randint(0, VOCAB, (2, 64), generator=generator).cuda()
    x = torch.randn(2, 64, 256, generator=generator).cuda()

    auto = layer(x, token_ids)  # flex on CUDA
    layer.backend = "reference"
    reference = layer(x, token_ids)
    layer.backend = "auto"
    torch.testing.assert_close(auto, reference, rtol=1e-4, atol=1e-5)

    compiled = torch.compile(layer, fullgraph=True)(x, token_ids)
    torch.testing.assert_close(compiled, auto, rtol=1e-4, atol=1e-5)
    compiled.sum().backward()
    assert all(p.grad is not None for p in layer.parameters())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        bf16 = layer(x, token_ids).float()
    relative = ((auto - bf16).abs().max() / auto.abs().max()).item()
    assert relative < 0.05, f"bf16 diverges from fp32 by {relative:.2e}"
