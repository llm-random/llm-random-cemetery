"""The export format (src/core/export.py): writing, checking and loading it.

documents/notes/ame_inference_plan.md, "Format 1: the export", step 2 of P0.
"""

import json
import os

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.core import export as ex
from src.core.memory_parallel import _find_banks

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOCAB = 96
SEQ = 16


def h4_config(attention="ame", overrides=()):
    """A full, resolved run config whose model is the tiny h4 stack."""
    extra = [f"common.attention.type={attention}"] if attention else []
    with initialize_config_dir(
        version_base=None,
        config_dir=os.path.join(REPO_ROOT, "configs", "_model", "h_balanced"),
    ):
        cfg = compose(
            config_name="h4",
            overrides=[
                f"common.sequence_length={SEQ}",
                f"common.vocab_size={VOCAB}",
                *extra,
                *overrides,
            ],
        )
    return OmegaConf.to_container(cfg, resolve=True)


def trained_model(config, seed=0):
    """A plain model whose weights are not the ones a fresh build would draw."""
    torch.manual_seed(seed)
    model = ex.plain_model(config, "cpu")
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.01 * torch.randn_like(parameter))
    return model.eval()


def meta_for(config, numerics=None, **fields):
    values = dict(
        config=config,
        created_by="test",
        step=9,
        n_steps=10,
        processed_tokens=1234,
        final=True,
        final_ce=3.25,
        wandb=None,
        code_commit=None,
        numerics=numerics or ex.training_numerics(config, world_size=1, cuda=False),
    )
    values.update(fields)
    return ex.make_meta(**values)


def ids(batch=2, seed=1):
    return torch.randint(
        0, VOCAB, (batch, SEQ), generator=torch.Generator().manual_seed(seed)
    )


# The attention gates (src/core/attention_gates.py): AME with A (recipe v5's
# Aelem_sig) and B, the dense attention with A; and recipe v5 with grouped heads:
# `gqa`, whose K banks are half as wide, and `gqka`, which groups the values alone; and
# recipe v5 with banks twice as wide.
# -> (gate weights in the h4 stack)
GATED = {
    "ame_gated": (
        "ame",
        [
            "++common.attention.ame={read_gate: elementwise, output_gate: "
            "elementwise, gate_activation: sigmoid}"
        ],
        8,
    ),
    "ame_v5_gqa": (
        "ame",
        [
            "++common.attention.ame={gqa: true, read_gate: elementwise, "
            "gate_activation: sigmoid}"
        ],
        4,
    ),
    "ame_v5_gqka": (
        "ame",
        [
            "++common.attention.ame={gqka: true, read_gate: elementwise, "
            "gate_activation: sigmoid}"
        ],
        4,
    ),
    "ame_v5_wide_banks": (
        "ame",
        [
            "++common.attention.ame={bank_dhead: 128, read_gate: elementwise, "
            "gate_activation: sigmoid}"
        ],
        4,
    ),
    "gqa_gated": (
        "gqa",
        ["++common.attention.gqa={read_gate: elementwise, gate_activation: sigmoid}"],
        4,
    ),
}


@pytest.mark.parametrize(
    "attention, overrides, gates",
    [("ame", [], 0), ("gqa", [], 0), *GATED.values()],
    ids=["ame", "gqa", *GATED],
)
def test_an_export_round_trips_bitwise(tmp_path, attention, overrides, gates):
    config = h4_config(attention, overrides)
    model = trained_model(config)
    assert len([k for k in model.state_dict() if "gate_proj" in k]) == gates
    folder = ex.write_export(
        str(tmp_path / "export" / "step_9"),
        model.state_dict(),
        config,
        meta_for(config),
    )
    assert sorted(os.listdir(folder)) == [
        "config.yaml",
        "meta.json",
        "model.safetensors",
    ]
    assert not os.path.exists(folder + ".tmp")

    loaded = ex.load_export(folder, numerics="fp32")
    original = model.state_dict()
    restored = loaded.model.state_dict()
    assert restored.keys() == original.keys()
    for key in original:
        assert torch.equal(restored[key], original[key]), key
    with torch.no_grad(), loaded.forward_context():
        assert torch.equal(loaded.model(ids()), model(ids()))
    assert loaded.meta["final_ce"] == 3.25
    assert loaded.config.common.vocab_size == VOCAB


def test_the_ame_banks_sit_under_their_own_names_in_controller_order():
    config = h4_config("ame")
    model = ex.plain_model(config, "cpu")
    keys = ex.bank_keys(model)
    by_tensor = {id(p): name for name, p in model.named_parameters()}
    found = [by_tensor[id(bank.weight)] for _, _, bank in _find_banks(model)]
    assert keys == found
    assert len(keys) == 2 * 4
    assert keys[0].endswith("q_bank.weight") and keys[1].endswith("k_bank.weight")


def test_a_dense_model_has_no_banks():
    assert ex.bank_keys(ex.plain_model(h4_config("gqa"), "meta")) == []


def test_writing_refuses_a_state_dict_that_is_not_the_plain_models(tmp_path):
    config = h4_config("ame")
    state = trained_model(config).state_dict()
    key = ex.bank_keys(ex.plain_model(config, "meta"))[0]

    missing = dict(state)
    missing.pop(key)
    with pytest.raises(ValueError, match="missing"):
        ex.write_export(str(tmp_path / "a"), missing, config, meta_for(config))

    extra = dict(state, **{"stray.weight": torch.zeros(1)})
    with pytest.raises(ValueError, match="unexpected"):
        ex.write_export(str(tmp_path / "b"), extra, config, meta_for(config))

    half = dict(state, **{key: state[key][:, :4].contiguous()})
    with pytest.raises(ValueError, match="shapes"):
        ex.write_export(str(tmp_path / "c"), half, config, meta_for(config))

    bf16 = dict(state, **{key: state[key].to(torch.bfloat16)})
    with pytest.raises(ValueError, match="dtypes"):
        ex.write_export(str(tmp_path / "d"), bf16, config, meta_for(config))
    assert not any(os.path.exists(tmp_path / name) for name in "abcd")


def test_an_existing_export_is_not_overwritten_unless_asked(tmp_path):
    config = h4_config("gqa")
    state = trained_model(config).state_dict()
    folder = str(tmp_path / "step_9")
    ex.write_export(folder, state, config, meta_for(config))
    with pytest.raises(FileExistsError):
        ex.write_export(folder, state, config, meta_for(config))
    ex.write_export(
        folder, state, config, meta_for(config, final_ce=1.5), overwrite=True
    )
    assert ex.read_meta(folder)["final_ce"] == 1.5


def test_a_stale_temporary_folder_is_replaced(tmp_path):
    config = h4_config("gqa")
    folder = str(tmp_path / "step_9")
    os.makedirs(folder + ".tmp")
    open(os.path.join(folder + ".tmp", "junk"), "w").close()
    ex.write_export(
        folder, trained_model(config).state_dict(), config, meta_for(config)
    )
    assert "junk" not in os.listdir(folder)
    assert not os.path.exists(folder + ".tmp")


def test_token_counts_are_copied_in(tmp_path):
    config = h4_config("gqa")
    counts = tmp_path / "token_counts.pt"
    torch.save({"occurrences": torch.arange(VOCAB)}, counts)
    folder = ex.write_export(
        str(tmp_path / "step_9"),
        trained_model(config).state_dict(),
        config,
        meta_for(config),
        token_counts=str(counts),
    )
    assert torch.equal(
        torch.load(os.path.join(folder, ex.TOKEN_COUNTS_FILE))["occurrences"],
        torch.arange(VOCAB),
    )


def test_an_unknown_format_or_version_is_refused(tmp_path):
    config = h4_config("gqa")
    folder = ex.write_export(
        str(tmp_path / "step_9"),
        trained_model(config).state_dict(),
        config,
        meta_for(config),
    )
    path = os.path.join(folder, ex.META_FILE)
    meta = json.load(open(path))
    for change in ({"format_version": 2}, {"format": "something-else"}):
        json.dump({**meta, **change}, open(path, "w"))
        with pytest.raises(ValueError):
            ex.load_export(folder)
    with pytest.raises(ValueError):
        ex.write_export(str(tmp_path / "x"), {}, config, {**meta, "format_version": 2})


def test_loading_is_strict_about_drift(tmp_path):
    """An export whose model no longer matches what today's code builds from its
    config fails to load -- the drift is reported, not silently half-loaded."""
    config = h4_config("gqa")
    folder = ex.write_export(
        str(tmp_path / "step_9"),
        trained_model(config).state_dict(),
        config,
        meta_for(config),
    )
    drifted = h4_config("gqa", overrides=["common.h=6"])
    with open(os.path.join(folder, ex.CONFIG_FILE), "w") as f:
        f.write(OmegaConf.to_yaml(OmegaConf.create(drifted)))
    with pytest.raises(RuntimeError):
        ex.load_export(folder)


def _numerics_export(tmp_path, **trained):
    config = h4_config("ame")
    numerics = {
        "world_size": 1,
        "distributed": None,
        "mem_parallel_size": None,
        "autocast_bf16": False,
        "bank_compute_dtype": None,
        **trained,
    }
    return ex.write_export(
        str(tmp_path / "step_9"),
        trained_model(config).state_dict(),
        config,
        meta_for(config, numerics=numerics),
    )


def _bank_dtypes(model):
    return {bank.weight.dtype for bank in ex._bank_embeddings(model)}


def test_as_trained_mirrors_an_autocast_run_with_bf16_banks(tmp_path):
    folder = _numerics_export(
        tmp_path, autocast_bf16=True, mem_parallel_size=1, bank_compute_dtype="bfloat16"
    )
    loaded = ex.load_export(folder)
    assert loaded.autocast_dtype == torch.bfloat16
    assert _bank_dtypes(loaded.model) == {torch.bfloat16}
    others = {
        p.dtype
        for name, p in loaded.model.named_parameters()
        if not name.endswith(("q_bank.weight", "k_bank.weight"))
    }
    assert others == {torch.float32}
    with torch.no_grad(), loaded.forward_context():
        assert torch.isfinite(loaded.model(ids()).float()).all()


def test_as_trained_mirrors_fsdp2_bf16_parameters(tmp_path):
    folder = _numerics_export(
        tmp_path,
        distributed="fsdp2",
        world_size=4,
        mem_parallel_size=4,
        bank_compute_dtype="bfloat16",
    )
    loaded = ex.load_export(folder)
    assert {p.dtype for p in loaded.model.parameters()} == {torch.bfloat16}
    assert loaded.autocast_dtype is None


def test_fp32_numerics_ignore_how_the_run_trained(tmp_path):
    folder = _numerics_export(
        tmp_path, autocast_bf16=True, mem_parallel_size=1, bank_compute_dtype="bfloat16"
    )
    loaded = ex.load_export(folder, numerics="fp32")
    assert {p.dtype for p in loaded.model.parameters()} == {torch.float32}
    assert loaded.autocast_dtype is None
    with pytest.raises(ValueError):
        ex.load_export(folder, numerics="bf16")


def test_training_numerics_follow_main_s_bank_dtype_rule():
    base = h4_config("ame")

    def with_trainer(**trainer):
        return {**base, "trainer": trainer}

    autocast = ex.training_numerics(
        with_trainer(autocast_bf16=True, mem_parallel_size=1), world_size=1
    )
    assert autocast["bank_compute_dtype"] == "bfloat16"
    fsdp2 = ex.training_numerics(
        with_trainer(
            distributed={"fsdp2": {"reshard_after_forward": True}, "ddp": None},
            mem_parallel_size=4,
        ),
        world_size=4,
    )
    assert fsdp2["distributed"] == "fsdp2" and fsdp2["bank_compute_dtype"] == "bfloat16"
    cpu = ex.training_numerics(
        with_trainer(mem_parallel_size=1), world_size=1, cuda=False
    )
    assert cpu["bank_compute_dtype"] == "float32"
    dense = ex.training_numerics(with_trainer(autocast_bf16=True), world_size=1)
    assert dense["bank_compute_dtype"] is None and dense["mem_parallel_size"] is None
