"""The final export from the trainer (T4), the standard configs (T5), the schema (T6).

documents/notes/ame_inference_plan.md, P0 step 16. With
`trainer.checkpoint.save.export_path` set, a run writes one export, after its final
checkpoint and from the same state: the plain model's fp32 tensors gathered to rank
0 (the FSDP2 shards and the memory-parallel bank slices), its config, its meta and
its token counts. It must equal what the converter makes of the final checkpoint,
bitwise; a run killed between the final checkpoint and the export gets the export
from its continuation, and nothing else.
"""

import json
import os
import re

import pytest
import torch

from src.core import checkpointing as ck
from src.core import export as ex

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAS_DATA = os.path.isdir(os.path.join(REPO_ROOT, "data")) and os.path.isdir(
    os.path.join(REPO_ROOT, "data_eval")
)
needs_data = pytest.mark.skipif(not HAS_DATA, reason="local dummy dataset not present")
AME = ["common.attention.type=ame", "trainer.count_token_updates=true"]
# AME recipe v5's read gate (src/core/attention_gates.py), as configs/standard has it.
V5_GATE = "++common.attention.ame={read_gate: elementwise, gate_activation: sigmoid}"
# Recipe v5 with grouped keys and values, as configs/ame_kv has it: the K banks are
# half as wide as the Q banks.
V5_GQA = (
    "++common.attention.ame={gqa: true, read_gate: elementwise, "
    "gate_activation: sigmoid}"
)
GATES = pytest.mark.parametrize(
    "gates", [[], [V5_GATE], [V5_GQA]], ids=["ungated", "v5_gate", "v5_gqa"]
)
EXPORT_FILES = {"model.safetensors", "config.yaml", "meta.json", "token_counts.pt"}


def logged_final_ce(output):
    match = re.search(r"final_ce over \d+ samples: ([0-9.]+)", output)
    assert match, output[-3000:]
    return float(match.group(1))


def tensors(folder):
    from safetensors.torch import load_file

    return load_file(os.path.join(folder, ex.MODEL_FILE))


def assert_bank_widths(folder, grouped):
    """Every K bank is as wide as its layer's Q bank, or half of it when grouped."""
    widths = {
        key: tensor.shape[1]
        for key, tensor in tensors(folder).items()
        if key.endswith("_bank.weight")
    }
    assert len(widths) == 2 * 4
    for key, width in widths.items():
        if key.endswith("k_bank.weight"):
            q_width = widths[key.replace("k_bank", "q_bank")]
            assert width == (q_width // 2 if grouped else q_width), key


def assert_bitwise(a, b):
    first, second = tensors(a), tensors(b)
    assert first.keys() == second.keys()
    unequal = [key for key in first if not torch.equal(first[key], second[key])]
    assert not unequal, unequal


def logits(folder):
    loaded = ex.load_export(folder, numerics="fp32")
    ids = torch.randint(
        0,
        loaded.meta["vocab_size"],
        (2, 16),
        generator=torch.Generator().manual_seed(0),
    )
    with torch.no_grad(), loaded.forward_context():
        return loaded.model(ids)


def assert_counts_equal(export_folder, checkpoint_folder):
    exported = torch.load(
        os.path.join(export_folder, ex.TOKEN_COUNTS_FILE), weights_only=False
    )
    saved = torch.load(
        os.path.join(checkpoint_folder, "token_counts.pt"), weights_only=False
    )
    for key in ("occurrences", "steps_seen"):
        assert torch.equal(exported[key], saved[key]), key


@pytest.mark.slow
@needs_data
@GATES
def test_a_run_writes_one_export_equal_to_its_final_checkpoint_s(tmp_path, gates):
    from run_helpers import main_py, scratch_dir

    save, export = str(tmp_path / "checkpoint"), str(tmp_path / "export")
    _, output = main_py(
        [
            *AME,
            *gates,
            "+trainer.mem_parallel_size=1",
            "trainer.n_steps=12",
            "trainer.checkpoint.save.interval=3",
            f"trainer.checkpoint.save.path={save}",
            f"trainer.checkpoint.save.export_path={export}",
        ],
        cwd=scratch_dir(tmp_path),
    )
    # The final export only: none at the periodic saves, and the periodic
    # checkpoints are gone once it exists.
    assert os.listdir(export) == ["step_11"]
    assert os.listdir(save) == ["step_11"]
    folder, final = os.path.join(export, "step_11"), os.path.join(save, "step_11")
    assert set(os.listdir(folder)) == EXPORT_FILES

    meta = ex.read_meta(folder)
    assert meta["created_by"] == "trainer"
    assert meta["final"] is True and meta["step"] == 11 and meta["n_steps"] == 12
    assert meta["final_ce"] == logged_final_ce(output)
    assert meta["source"]["checkpoint"] == os.path.abspath(final)
    assert meta["training_numerics"] == {
        "device": "cpu",
        "world_size": 1,
        "distributed": None,
        "mem_parallel_size": 1,
        "autocast_bf16": False,
        "bank_compute_dtype": "float32",
    }
    assert_counts_equal(folder, final)

    converted = ex.convert_checkpoint(
        final, ex.read_config(folder), out=str(tmp_path / "converted"), cuda=False
    )
    assert_bitwise(folder, converted)
    # Loads strict, and computes what the final model computes.
    assert torch.equal(logits(folder), logits(converted))
    # One read gate per layer of the 4-layer stack, when on.
    assert len([k for k in tensors(folder) if "read_gate_proj" in k]) == 4 * len(gates)
    assert_bank_widths(folder, grouped=gates == [V5_GQA])


@pytest.mark.slow
@needs_data
@GATES
def test_four_ranks_fsdp2_and_sliced_banks_export_what_the_converter_does(
    tmp_path, gates
):
    """FSDP2 shards and banks at mem_parallel_size 4 (the standard 4-GPU layout),
    gathered to rank 0 in memory -- equal to the converter's reading of the DCP
    shards and the four v2 sidecars."""
    from run_helpers import main_py, scratch_dir

    save, export = str(tmp_path / "checkpoint"), str(tmp_path / "export")
    main_py(
        [
            *AME,
            *gates,
            "+trainer.mem_parallel_size=4",
            "common.batch_size=8",
            "trainer.n_steps=6",
            f"trainer.checkpoint.save.path={save}",
            f"trainer.checkpoint.save.export_path={export}",
        ],
        cwd=scratch_dir(tmp_path),
        ranks=4,
    )
    folder, final = os.path.join(export, "step_5"), os.path.join(save, "step_5")
    meta = ex.read_meta(folder)
    assert meta["training_numerics"]["distributed"] == "fsdp2"
    assert meta["training_numerics"]["world_size"] == 4
    assert meta["training_numerics"]["mem_parallel_size"] == 4
    assert len([n for n in os.listdir(final) if n.startswith("memory_parallel")]) == 4

    converted = ex.convert_checkpoint(
        final, ex.read_config(folder), out=str(tmp_path / "converted"), cuda=False
    )
    assert_bitwise(folder, converted)
    assert_counts_equal(folder, final)
    assert len([k for k in tensors(folder) if "read_gate_proj" in k]) == 4 * len(gates)
    assert_bank_widths(folder, grouped=gates == [V5_GQA])


@pytest.mark.slow
@needs_data
def test_a_run_that_died_before_its_export_gets_only_the_export(tmp_path):
    """The export fails after the final checkpoint is complete (its parent is a
    file), as a job killed at that moment would leave it. The continuation finds
    the run finished: it trains nothing, rewrites nothing, writes the export and
    clears the periodic checkpoints the dead job left."""
    from run_helpers import losses_by_step, main_py, scratch_dir

    workdir = scratch_dir(tmp_path)
    save = str(tmp_path / "checkpoint")
    blocker = tmp_path / "blocker"
    blocker.write_text("not a folder")
    export = str(blocker / "export")
    overrides = [
        *AME,
        "+trainer.mem_parallel_size=1",
        "trainer.n_steps=12",
        "trainer.checkpoint.save.interval=3",
        "trainer.checkpoint.resume=auto",
        f"trainer.checkpoint.save.path={save}",
        f"trainer.checkpoint.save.export_path={export}",
    ]
    code, first = main_py(overrides, cwd=workdir, check=False)
    assert code != 0 and "Checkpoint complete" in first
    final = os.path.join(save, "step_11")
    assert ck.read_checkpoint_meta(final)["final"] is True
    assert sorted(os.listdir(save)) != ["step_11"]  # the periodic ones are still there
    before = os.path.getmtime(os.path.join(final, ck.META_FILE))

    blocker.unlink()
    _, again = main_py(overrides, cwd=workdir)
    assert "had already finished" in again
    assert losses_by_step(again) == {}
    assert os.path.getmtime(os.path.join(final, ck.META_FILE)) == before
    assert sorted(os.listdir(save)) == ["step_11"]
    folder = os.path.join(export, "step_11")
    meta = ex.read_meta(folder)
    assert meta["final_ce"] == logged_final_ce(first)
    assert meta["source"]["checkpoint"] == os.path.abspath(final)
    assert_counts_equal(folder, final)
    converted = ex.convert_checkpoint(
        final, ex.read_config(folder), out=str(tmp_path / "converted"), cuda=False
    )
    assert_bitwise(folder, converted)

    # And once it exists, another continuation leaves it alone.
    written = os.path.getmtime(os.path.join(folder, ex.META_FILE))
    _, third = main_py(overrides, cwd=workdir)
    assert "The export of" in third and "exists" in third
    assert os.path.getmtime(os.path.join(folder, ex.META_FILE)) == written


def test_finding_an_export_matches_its_source_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "300")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    export = str(tmp_path / "export")
    for job, task, source in (
        ("100", "1", "a/step_9"),
        ("200", "1", "b/step_9"),
        ("200", "2", "c/step_9"),
    ):
        folder = os.path.join(export, job, task, "step_9")
        os.makedirs(folder)
        meta = {"format": ex.EXPORT_FORMAT, "format_version": ex.EXPORT_FORMAT_VERSION}
        meta["source"] = {"checkpoint": os.path.abspath(source)}
        with open(os.path.join(folder, ex.META_FILE), "w") as f:
            json.dump(meta, f)
    os.makedirs(os.path.join(export, "200", "1", "step_9.tmp"))
    assert ex.find_export(export, "b/step_9") == os.path.join(
        export, "200", "1", "step_9"
    )
    assert ex.find_export(export, "a/step_9") == os.path.join(
        export, "100", "1", "step_9"
    )
    assert ex.find_export(export, "c/step_9") is None  # another task's
    assert ex.find_export(export, "d/step_9") is None


def _compose(config_dir, name, overrides=()):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(version_base=None, config_dir=config_dir):
        return compose(config_name=name, overrides=list(overrides))


STANDARD = os.path.join(REPO_ROOT, "configs", "standard")
STANDARD_CONFIGS = sorted(
    name[: -len(".yaml")] for name in os.listdir(STANDARD) if name.endswith(".yaml")
)


@pytest.mark.parametrize("name", STANDARD_CONFIGS)
def test_the_standard_configs_export_count_and_continue(name):
    from src.definitions import validate

    cfg = _compose(STANDARD, name)
    validate(cfg)
    checkpoint = cfg.trainer.checkpoint
    assert checkpoint.save.export_path == "export"
    assert checkpoint.resume == "auto" and checkpoint.requeue is True
    assert checkpoint.save.keep_last == 2
    assert checkpoint.save.interval > 0
    assert cfg.trainer.count_token_updates is True


def test_an_export_path_without_a_checkpoint_is_refused(tmp_path):
    from src.definitions import validate

    configs = os.path.join(REPO_ROOT, "configs")
    cfg = _compose(
        configs,
        "tiny_local",
        [
            "trainer.checkpoint.save.export_path=export",
            "trainer.checkpoint.save.path=null",
        ],
    )
    with pytest.raises(ValueError, match="export_path needs a nano checkpoint"):
        validate(cfg)
    validate(
        _compose(
            configs,
            "tiny_local",
            [
                "trainer.checkpoint.save.export_path=export",
                f"trainer.checkpoint.save.path={tmp_path}",
            ],
        )
    )


def test_without_the_key_no_export_is_asked_for():
    cfg = _compose(os.path.join(REPO_ROOT, "configs"), "tiny_local")
    assert cfg.trainer.checkpoint.save.export_path is None
