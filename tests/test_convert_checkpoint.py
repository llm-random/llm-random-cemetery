"""The converter: every checkpoint layout written so far, into an export.

documents/notes/ame_inference_plan.md, "The converter" and P0 step 3. The fixtures are
real checkpoints written by Trainer.save_checkpoint (tests/checkpoint_fixtures.py), and
the bar is the same everywhere: the export, loaded on its own, computes bitwise the
same logits as the model that was saved.
"""

import os
import shutil

import pytest
import torch
from omegaconf import OmegaConf

import checkpoint_fixtures as fx
from src.core import export as ex


def export_logits(folder):
    loaded = ex.load_export(folder, numerics="fp32")
    with torch.no_grad(), loaded.forward_context():
        return loaded.model(fx.probe_ids()), loaded


@pytest.fixture(scope="module")
def single_ame(tmp_path_factory):
    return fx.write_single_process(str(tmp_path_factory.mktemp("single_ame")))


@pytest.fixture(scope="module")
def ddp_mp4(tmp_path_factory):
    return fx.write_multi_rank(str(tmp_path_factory.mktemp("ddp_mp4")), "ddp", 4)


@pytest.fixture(scope="module")
def ddp_mp2(tmp_path_factory):
    return fx.write_multi_rank(str(tmp_path_factory.mktemp("ddp_mp2")), "ddp", 2)


@pytest.fixture(scope="module")
def fsdp2_mp4(tmp_path_factory):
    return fx.write_multi_rank(str(tmp_path_factory.mktemp("fsdp2_mp4")), "fsdp2", 4)


def test_the_legacy_fixture_is_the_old_1gpu_layout(single_ame):
    files = sorted(os.listdir(single_ame["folder"]))
    assert files == [
        "__model_checkpoint_filename.pt",
        "__training_state_filename.pt",
        "memory_parallel_rank0.pt",
    ]


def test_a_1gpu_ame_checkpoint_converts_bitwise(single_ame, tmp_path):
    folder = ex.convert_checkpoint(
        single_ame["folder"],
        single_ame["config"],
        out=str(tmp_path / "export"),
        final_ce=3.5,
        cuda=False,
    )
    logits, loaded = export_logits(folder)
    assert torch.equal(logits, single_ame["logits"])
    meta = loaded.meta
    assert meta["source"]["backbone_layout"] == "torch_save"
    assert meta["source"]["sidecars"] == "v1"
    assert meta["step"] == fx.STEPS - 1 and meta["final"] is True
    assert meta["processed_tokens"] == 1234 and meta["final_ce"] == 3.5
    assert meta["training_numerics"]["mem_parallel_size"] is None  # not in the config
    assert meta["created_by"] == "convert_checkpoint"


@pytest.mark.parametrize("attention, mem_parallel", [("gqa", False), ("ame", False)])
def test_checkpoints_without_sidecars_convert_bitwise(
    tmp_path, attention, mem_parallel
):
    fixture = fx.write_single_process(str(tmp_path / "run"), attention, mem_parallel)
    assert not any(
        n.startswith("memory_parallel") for n in os.listdir(fixture["folder"])
    )
    folder = ex.convert_checkpoint(
        fixture["folder"], fixture["config"], out=str(tmp_path / "export"), cuda=False
    )
    logits, loaded = export_logits(folder)
    assert torch.equal(logits, fixture["logits"])
    assert loaded.meta["source"]["sidecars"] == "none"


@pytest.mark.parametrize("fixture_name", ["ddp_mp4", "ddp_mp2"])
def test_4_rank_ddp_checkpoints_convert_bitwise(request, fixture_name, tmp_path):
    fixture = request.getfixturevalue(fixture_name)
    assert (
        len(
            [
                n
                for n in os.listdir(fixture["folder"])
                if n.startswith("memory_parallel_rank")
            ]
        )
        == 4
    )
    folder = ex.convert_checkpoint(
        fixture["folder"], fixture["config"], out=str(tmp_path / "export"), cuda=False
    )
    logits, loaded = export_logits(folder)
    assert torch.equal(logits, fixture["logits"])
    source = loaded.meta["source"]
    assert source["backbone_layout"] == "torch_save"
    assert source["stripped_prefixes"] == ["module."]
    assert loaded.meta["training_numerics"]["world_size"] == 4


def test_a_4_rank_fsdp2_checkpoint_converts_bitwise(fsdp2_mp4, tmp_path):
    assert ".metadata" in os.listdir(fsdp2_mp4["folder"])
    folder = ex.convert_checkpoint(
        fsdp2_mp4["folder"],
        fsdp2_mp4["config"],
        out=str(tmp_path / "export"),
        cuda=False,
    )
    logits, loaded = export_logits(folder)
    assert torch.equal(logits, fsdp2_mp4["logits"])
    assert loaded.meta["source"]["backbone_layout"] == "dcp"
    assert loaded.meta["source"]["stripped_prefixes"] == []


# The attention gates (src/core/attention_gates.py) in the layouts the gate study's runs
# wrote with ame_main's save code: one GPU (torch.save and the rank-0 sidecar) and four
# with FSDP2 (DCP and a v1 sidecar per rank). Plain Linears, so the converter carries
# them like any backbone weight; the dense attention's gate too.
@pytest.fixture(scope="module")
def single_ame_gated(tmp_path_factory):
    return fx.write_single_process(
        str(tmp_path_factory.mktemp("single_ame_gated")), overrides=fx.AME_GATES
    )


@pytest.fixture(scope="module")
def fsdp2_mp4_gated(tmp_path_factory):
    return fx.write_multi_rank(
        str(tmp_path_factory.mktemp("fsdp2_mp4_gated")),
        "fsdp2",
        4,
        overrides=fx.AME_GATES,
    )


def gate_weights(loaded):
    return [key for key in loaded.model.state_dict() if "gate_proj" in key]


def test_a_gated_1gpu_ame_checkpoint_converts_bitwise(single_ame_gated, tmp_path):
    folder = ex.convert_checkpoint(
        single_ame_gated["folder"],
        single_ame_gated["config"],
        out=str(tmp_path / "export"),
        cuda=False,
    )
    logits, loaded = export_logits(folder)
    assert torch.equal(logits, single_ame_gated["logits"])
    assert loaded.meta["source"]["sidecars"] == "v1"
    assert len(gate_weights(loaded)) == 2 * 4  # A and B in each of h4's 4 layers


def test_a_gated_dense_checkpoint_converts_bitwise(tmp_path):
    fixture = fx.write_single_process(
        str(tmp_path / "run"), "gqa", False, overrides=fx.DENSE_GATE
    )
    folder = ex.convert_checkpoint(
        fixture["folder"], fixture["config"], out=str(tmp_path / "export"), cuda=False
    )
    logits, loaded = export_logits(folder)
    assert torch.equal(logits, fixture["logits"])
    assert len(gate_weights(loaded)) == 4


def test_a_gated_4_rank_fsdp2_checkpoint_converts_bitwise(fsdp2_mp4_gated, tmp_path):
    folder = ex.convert_checkpoint(
        fsdp2_mp4_gated["folder"],
        fsdp2_mp4_gated["config"],
        out=str(tmp_path / "export"),
        cuda=False,
    )
    logits, loaded = export_logits(folder)
    assert torch.equal(logits, fsdp2_mp4_gated["logits"])
    assert loaded.meta["source"]["backbone_layout"] == "dcp"
    assert len(gate_weights(loaded)) == 2 * 4


def _copy_checkpoint(fixture, destination):
    shutil.copytree(fixture["folder"], destination)
    return str(destination)


def test_a_missing_sidecar_is_refused(ddp_mp4, tmp_path):
    folder = _copy_checkpoint(ddp_mp4, tmp_path / "step_2")
    os.remove(os.path.join(folder, "memory_parallel_rank3.pt"))
    with pytest.raises(ValueError, match="one per rank"):
        ex.convert_checkpoint(folder, ddp_mp4["config"], out=str(tmp_path / "e"))


def test_a_diverged_replica_is_refused(ddp_mp2, tmp_path):
    folder = _copy_checkpoint(ddp_mp2, tmp_path / "step_2")
    path = os.path.join(folder, "memory_parallel_rank2.pt")  # a replica of slice 0
    state = torch.load(path, weights_only=False)
    assert state["mp_rank"] == 0
    state["masters"][0] = state["masters"][0] + 1.0
    torch.save(state, path)
    with pytest.raises(ValueError, match="replica"):
        ex.convert_checkpoint(folder, ddp_mp2["config"], out=str(tmp_path / "e"))


def test_a_config_that_does_not_match_the_sidecars_is_refused(single_ame, tmp_path):
    wider = fx.h4_config("ame", overrides=["common.h=6"])
    with pytest.raises((ValueError, RuntimeError)):
        ex.convert_checkpoint(single_ame["folder"], wider, out=str(tmp_path / "e"))


def test_a_swapped_bank_pair_is_caught_only_by_the_function_check(single_ame, tmp_path):
    """q_bank and k_bank have the same shape, so a v1 sidecar's positional list can
    swap them without any file-level check noticing. What catches it is computing
    with the export: the logits move. On real checkpoints that check is the holdout
    CE against the run's final_ce (P0 step 5)."""
    folder = _copy_checkpoint(single_ame, tmp_path / "step_2")
    path = os.path.join(folder, "memory_parallel_rank0.pt")
    state = torch.load(path, weights_only=False)
    state["masters"][0], state["masters"][1] = state["masters"][1], state["masters"][0]
    torch.save(state, path)
    converted = ex.convert_checkpoint(
        folder, single_ame["config"], out=str(tmp_path / "e"), cuda=False
    )
    logits, _ = export_logits(converted)
    assert not torch.equal(logits, single_ame["logits"])


@pytest.mark.parametrize("ids", [("6449445", "0"), ()])
def test_the_default_export_lands_in_the_experiment_dir(single_ame, tmp_path, ids):
    exp = tmp_path / "llmrandom_cemetery" / "std_ame_h12_2026-11-27"
    step_dir = exp.joinpath("checkpoint", *ids, f"step_{fx.STEPS - 1}")
    shutil.copytree(single_ame["folder"], step_dir)
    config = dict(single_ame["config"])
    config["trainer"] = {
        **config["trainer"],
        "checkpoint": {"save": {**fx.SAVE, "path": "checkpoint"}},
    }
    folder = ex.convert_checkpoint(str(step_dir), config, cuda=False)
    assert folder == str(exp.joinpath("export", *ids, f"step_{fx.STEPS - 1}"))
    assert torch.equal(export_logits(folder)[0], single_ame["logits"])


def test_without_a_known_layout_out_is_required(single_ame, tmp_path):
    folder = _copy_checkpoint(single_ame, tmp_path / "somewhere" / "step_2")
    with pytest.raises(ValueError, match="pass out"):
        ex.convert_checkpoint(folder, single_ame["config"])


def test_the_source_is_never_modified(single_ame, tmp_path):
    before = {
        name: os.path.getmtime(os.path.join(single_ame["folder"], name))
        for name in os.listdir(single_ame["folder"])
    }
    ex.convert_checkpoint(
        single_ame["folder"], single_ame["config"], out=str(tmp_path / "e"), cuda=False
    )
    after = {
        name: os.path.getmtime(os.path.join(single_ame["folder"], name))
        for name in os.listdir(single_ame["folder"])
    }
    assert after == before


def test_the_cli_converts_with_a_config_file(single_ame, tmp_path, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "convert_checkpoint_cli",
        os.path.join(fx.REPO_ROOT, "scripts", "convert_checkpoint.py"),
    )
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    config_path = tmp_path / "run.yaml"
    config_path.write_text(OmegaConf.to_yaml(OmegaConf.create(single_ame["config"])))
    out = tmp_path / "export"
    cli.main(
        [
            "--checkpoint",
            single_ame["folder"],
            "--config",
            str(config_path),
            "--out",
            str(out),
            "--final-ce",
            "3.25",
        ]
    )
    assert capsys.readouterr().out.strip() == str(out)
    meta = ex.read_meta(str(out))
    assert meta["final_ce"] == 3.25
    assert meta["source"]["config_from"].startswith("file:")


def test_the_cli_works_in_a_fresh_process(single_ame, tmp_path):
    """A fresh interpreter imports the model code for the first time inside
    plain_model; under a torch.device context that tripped a circular import of
    torch._dynamo, which pytest -- having imported the model code already -- never
    saw. The CLI is run as its own process to keep that covered."""
    import subprocess
    import sys

    config_path = tmp_path / "run.yaml"
    config_path.write_text(OmegaConf.to_yaml(OmegaConf.create(single_ame["config"])))
    out = tmp_path / "export"
    result = subprocess.run(
        [
            sys.executable,
            os.path.join(fx.REPO_ROOT, "scripts", "convert_checkpoint.py"),
            "--checkpoint",
            single_ame["folder"],
            "--config",
            str(config_path),
            "--out",
            str(out),
            "--wandb-path",
            "ideas_cv/nano-ame/abcd1234",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    meta = ex.read_meta(str(out))
    assert meta["wandb"] == {
        "entity": "ideas_cv",
        "project": "nano-ame",
        "run_id": "abcd1234",
    }
    assert torch.equal(export_logits(str(out))[0], single_ame["logits"])


def test_the_logged_final_ce_is_read_under_its_prefix():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "convert_checkpoint_cli",
        os.path.join(fx.REPO_ROOT, "scripts", "convert_checkpoint.py"),
    )
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    assert cli.logged_final_ce({"steps/final_ce": 3.14453125}) == 3.14453125
    assert cli.logged_final_ce({"final_ce": 2.5, "steps/final_ce": 9.0}) == 2.5
    assert cli.logged_final_ce({}) is None


# ---------------------------------------------------------------------------
# Checkpoints the save code writes now: v2 sidecars (T2), by name.


@pytest.fixture(scope="module")
def single_ame_v2(tmp_path_factory):
    return fx.write_single_process(
        str(tmp_path_factory.mktemp("single_ame_v2")), legacy=False
    )


@pytest.fixture(scope="module")
def ddp_mp4_v2(tmp_path_factory):
    return fx.write_multi_rank(
        str(tmp_path_factory.mktemp("ddp_mp4_v2")), "ddp", 4, legacy=False
    )


@pytest.fixture(scope="module")
def fsdp2_mp2_v2(tmp_path_factory):
    return fx.write_multi_rank(
        str(tmp_path_factory.mktemp("fsdp2_mp2_v2")), "fsdp2", 2, legacy=False
    )


@pytest.mark.parametrize(
    "fixture_name", ["single_ame_v2", "ddp_mp4_v2", "fsdp2_mp2_v2"]
)
def test_todays_checkpoints_convert_bitwise(request, fixture_name, tmp_path):
    fixture = request.getfixturevalue(fixture_name)
    names = os.listdir(fixture["folder"])
    assert not any(n.startswith("memory_parallel_rank") for n in names)
    slices = [n for n in names if n.startswith("memory_parallel_slice")]
    mp = {"single_ame_v2": 1, "ddp_mp4_v2": 4, "fsdp2_mp2_v2": 2}[fixture_name]
    assert sorted(slices) == [f"memory_parallel_slice{r}of{mp}.pt" for r in range(mp)]
    folder = ex.convert_checkpoint(
        fixture["folder"], fixture["config"], out=str(tmp_path / "export"), cuda=False
    )
    logits, loaded = export_logits(folder)
    assert torch.equal(logits, fixture["logits"])
    assert loaded.meta["source"]["sidecars"] == "v2"


def test_a_v2_sidecar_naming_other_banks_is_refused(single_ame_v2, tmp_path):
    folder = _copy_checkpoint(single_ame_v2, tmp_path / "step_2")
    path = os.path.join(folder, "memory_parallel_slice0of1.pt")
    state = torch.load(path, weights_only=False)
    first = next(iter(state["banks"]))
    state["banks"]["renamed.weight"] = state["banks"].pop(first)
    torch.save(state, path)
    with pytest.raises(ValueError, match="not the plain model"):
        ex.convert_checkpoint(folder, single_ame_v2["config"], out=str(tmp_path / "e"))


def test_an_incomplete_set_of_v2_slices_is_refused(ddp_mp4_v2, tmp_path):
    folder = _copy_checkpoint(ddp_mp4_v2, tmp_path / "step_2")
    os.remove(os.path.join(folder, "memory_parallel_slice2of4.pt"))
    with pytest.raises(ValueError, match="complete set"):
        ex.convert_checkpoint(folder, ddp_mp4_v2["config"], out=str(tmp_path / "e"))
