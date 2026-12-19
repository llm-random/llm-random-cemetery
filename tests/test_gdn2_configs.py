"""configs/gdn2: the GDN-2 recipes, their 4-GPU twins and the smokes on entropy and LEM.

documents/notes/gdn2_baseline_plan.md. The model widths come from that document's
tables: the feed-forward of every layout is the multiple of 32 that brings the model
closest to the standard dense model's active parameters, so the numbers are pinned here
on the real model. Every file is held to the file it was copied from: what its header
does not list must be the same.
"""

import copy
import functools
import os

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

import resolver  # noqa: F401
from src.core.ame import AMEAttention
from src.core.mfu import model_flops_per_token
from src.definitions import check_point, job_gpu_count, validate

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENS = 2048  # what the model sees of a row of 2049

# recipe -> (layout, H, the standard config it is a copy of)
RECIPES = {
    "gdn2_h12": ("pure", 12, "dense_h12"),
    "gdn2_dense31_h12": ("dense31", 12, "dense_h12"),
    "gdn2_ame31_h12": ("ame31", 12, "ame_h12"),
    "gdn2_h16": ("pure", 16, "dense_h16"),
    "gdn2_dense31_h16": ("dense31", 16, "dense_h16"),
    "gdn2_ame31_h16": ("ame31", 16, "ame_h16"),
}
# 4-GPU twin -> (recipe, the standard 4-GPU config whose parallel settings it has)
FOUR_GPUS = {
    "gdn2_h16_4gpu": ("gdn2_h16", "dense_h16_4gpu"),
    "gdn2_dense31_h16_4gpu": ("gdn2_dense31_h16", "dense_h16_4gpu"),
    "gdn2_ame31_h16_4gpu": ("gdn2_ame31_h16", "ame_h16_4gpu"),
}
# smoke -> (recipe, steps, warmup steps)
SMOKES = {
    "smoke_gdn2_h12_entropy": ("gdn2_h12", 150, 38),
    "smoke_gdn2_dense31_h12_entropy": ("gdn2_dense31_h12", 150, 38),
    "smoke_gdn2_ame31_h12_entropy": ("gdn2_ame31_h12", 150, 38),
    "smoke_gdn2_h16_4gpu_entropy": ("gdn2_h16_4gpu", 60, 20),
    "smoke_gdn2_ame31_h16_4gpu_entropy": ("gdn2_ame31_h16_4gpu", 60, 20),
    "smoke_gdn2_h12_lem": ("gdn2_h12", 150, 38),
    "smoke_gdn2_h16_4gpu_lem": ("gdn2_h16_4gpu", 60, 20),
}
# A smoke's cluster: the end of its name. Its partition, and its kernel's folder.
PARTITIONS = {"entropy": "h100", "lem": "plgrid-lem-gpu-h100"}
PYLIBS = {
    "entropy": "$HOME/gdn2_tools/pylib",
    "lem": "$USER_HOME_PATH/gdn2_tools/pylib",
}
EVERY_CONFIG = [*RECIPES, *FOUR_GPUS, *SMOKES]

# The document's tables. Active parameters and training FLOPs per token at 2048 tokens.
DENSE = {
    12: (183_454_896, 1_095_303_168),
    16: (354_715_392, 2_221_670_400),
    20: (620_351_920, 3_964_600_320),
}
# layout -> {H: (dff, active parameters, FLOPs)}
MATCHED = {
    "pure": {
        12: (2144, 183_880_008, 892_477_440),
        16: (2912, 355_470_464, 1_861_091_328),
        20: (3680, 621_531_080, 3_401_195_520),
    },
    "dense31": {
        12: (2368, 183_552_546, 941_856_768),
        16: (3200, 354_888_480, 1_948_876_800),
        20: (4032, 620_621_890, 3_538_360_320),
    },
    "ame31": {
        12: (2368, 183_561_834, 941_884_416),
        16: (3200, 354_904_992, 1_948_925_952),
        20: (4032, 620_647_690, 3_538_437_120),
    },
}
# The 1:1 hybrids have no config: the width, and the distance to dense in percent.
MATCHED_11 = {
    "dense11": {12: (2592, -0.125), 16: (3488, -0.115), 20: (4384, -0.103)},
    "ame11": {12: (2592, -0.115), 16: (3488, -0.106), 20: (4384, -0.095)},
}
DENSE_OPTIONS = "gqa={qk_norm: true, shift: true}"
AME_OPTIONS = (
    "ame={shift: true, bank_init_std: 1.0e-4, read_gate: elementwise, "
    "gate_activation: sigmoid}"
)
# layout -> the options that turn a standard dense config into it
OVERRIDES = {
    "pure": [],
    "dense31": ["mix={type: gqa, layers: every_4th}", DENSE_OPTIONS],
    "ame31": ["mix={type: ame, layers: every_4th}", AME_OPTIONS],
    "dense11": ["mix={type: gqa, layers: every_2nd}", DENSE_OPTIONS],
    "ame11": ["mix={type: ame, layers: every_2nd}", AME_OPTIONS],
}


@functools.lru_cache(maxsize=None)
def _compose(directory, name, overrides=()):
    """A config composed from its own directory, as `--config-path configs/<directory>`
    composes it."""
    with initialize_config_dir(
        version_base=None, config_dir=os.path.join(REPO_ROOT, "configs", directory)
    ):
        return compose(config_name=name, overrides=list(overrides))


def _plain(cfg):
    return OmegaConf.to_container(cfg, resolve=False)


def _differences(a, b, path=""):
    """The dotted paths at which two plain containers differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        found = set()
        for key in set(a) | set(b):
            where = f"{path}.{key}" if path else str(key)
            if key not in a or key not in b:
                found.add(where)
            else:
                found |= _differences(a[key], b[key], where)
        return found
    return set() if a == b else {path}


def _model(cfg):
    # Of a copy: the feed-forward's gate_fn refers to another node of the config, and
    # hydra resolves that node in place.
    cfg = copy.deepcopy(cfg)
    with torch.device("meta"):
        return instantiate(cfg.model, _convert_="all")


def _active_parameters(model):
    """Every parameter, and of an AME bank the one row a token reads: the rule that
    matched AME to dense (tests/test_ame_gates.py)."""
    banks = {
        id(bank.weight)
        for layer in model.modules()
        if isinstance(layer, AMEAttention)
        for bank in (layer.q_bank, layer.k_bank)
    }
    return sum(p.shape[-1] if id(p) in banks else p.numel() for p in model.parameters())


def _from_dense(layout, h, dff):
    """A layout built from the standard dense config of its H by overrides."""
    attention = [f"++common.attention.{option}" for option in OVERRIDES[layout]]
    overrides = (
        "common.attention.type=gdn2",
        "common.attention.qk_norm=null",
        "common.attention.shift=null",
        f"++common.dff={dff}",
        *attention,
    )
    return _model(_compose("standard", f"dense_h{h}", overrides))


def _attention_types(model):
    return [type(b.attention_layer.layer).__name__ for b in model.encoder.blocks]


def _expected_types(layout, h):
    partner = "AMEAttention" if layout.startswith("ame") else "RoPEAttention"
    every = {"pure": h + 1, "dense31": 4, "ame31": 4, "dense11": 2, "ame11": 2}[layout]
    return [partner if (i + 1) % every == 0 else "GatedDeltaNet2" for i in range(h)]


def test_the_directory_holds_these_configs_and_two_parts():
    names = {name[:-5] for name in os.listdir(os.path.join(REPO_ROOT, "configs/gdn2"))}
    assert names == {*EVERY_CONFIG, "_smoke_entropy", "_smoke_lem"}


@pytest.mark.parametrize("name", EVERY_CONFIG)
def test_every_config_passes_the_submit_checks_and_builds(name):
    cfg = _compose("gdn2", name)
    validate(cfg)
    check_point(_plain(cfg))  # run_exp.py's check, on every grid point
    recipe = {**FOUR_GPUS, **SMOKES}.get(name, (name,))[0]
    recipe = FOUR_GPUS.get(recipe, (recipe,))[0]
    layout, h, _ = RECIPES[recipe]
    model = _model(cfg)
    assert _attention_types(model) == _expected_types(layout, h)
    assert cfg.common.dff == MATCHED[layout][h][0]
    gpus = 4 if "4gpu" in name else 1
    assert job_gpu_count(cfg) == gpus
    # The AME hybrid's banks take the memory-parallel path, as AME's own runs do.
    assert cfg.trainer.mem_parallel_size == (gpus if layout == "ame31" else None)


# ---------------------------------------------------------------------------
# Matching.


@pytest.mark.parametrize("h", DENSE)
def test_the_dense_models_are_the_tables_reference(h):
    model = _model(_compose("standard", f"dense_h{h}"))
    found = _active_parameters(model), model_flops_per_token(model, TOKENS)
    assert found == DENSE[h]


@pytest.mark.parametrize("name", RECIPES)
def test_a_recipe_has_the_tables_parameters_and_flops(name):
    layout, h, _ = RECIPES[name]
    _, active, flops = MATCHED[layout][h]
    model = _model(_compose("gdn2", name))
    assert _active_parameters(model) == active
    assert model_flops_per_token(model, TOKENS) == flops
    assert abs(active / DENSE[h][0] - 1) < 0.003


@pytest.mark.parametrize("h", DENSE)
@pytest.mark.parametrize("layout", MATCHED)
def test_the_tables_rows_and_no_other_width_is_closer(layout, h):
    """The three layouts at every size, h20 included, built from the dense config."""
    dff, active, flops = MATCHED[layout][h]
    model = _from_dense(layout, h, dff)
    assert _attention_types(model) == _expected_types(layout, h)
    assert _active_parameters(model) == active
    assert model_flops_per_token(model, TOKENS) == flops
    distance = abs(active - DENSE[h][0])
    for other in (dff - 32, dff + 32):
        other_distance = _active_parameters(_from_dense(layout, h, other)) - DENSE[h][0]
        assert abs(other_distance) > distance, other


@pytest.mark.parametrize("h", DENSE)
@pytest.mark.parametrize("layout", MATCHED_11)
def test_the_widths_of_the_layouts_without_a_config(layout, h):
    dff, percent = MATCHED_11[layout][h]
    model = _from_dense(layout, h, dff)
    assert _attention_types(model) == _expected_types(layout, h)
    active = _active_parameters(model)
    assert round(100 * (active / DENSE[h][0] - 1), 3) == percent
    for other in (dff - 32, dff + 32):
        other_distance = _active_parameters(_from_dense(layout, h, other)) - DENSE[h][0]
        assert abs(other_distance) > abs(active - DENSE[h][0]), other


# ---------------------------------------------------------------------------
# Each file against the one it was copied from, composed and unresolved.

NAMES = {
    "infrastructure.slurm.job-name",
    "infrastructure.metric_logger.name",
    "infrastructure.metric_logger.tags",
}
# An hour of training between checkpoints, and room for the whole run.
SPEED = {"trainer.checkpoint.save.interval", "infrastructure.slurm.time"}


@pytest.mark.parametrize("name", RECIPES)
def test_a_recipe_is_its_standard_twin_but_for_its_header(name):
    layout, h, twin = RECIPES[name]
    a, b = _plain(_compose("gdn2", name)), _plain(_compose("standard", twin))
    expected = NAMES | SPEED | {"common.attention.type", "common.dff"}
    if layout != "pure":
        expected.add("common.attention.mix")
    if layout != "ame31":
        expected |= {"common.attention.qk_norm", "common.attention.shift"}
    if layout == "dense31":
        expected.add("common.attention.gqa")
    if h == 16 and layout != "ame31":
        expected.add("trainer.learning_rate")  # the dense twin's is 9
    assert _differences(a, b) == expected
    assert a["trainer"]["learning_rate"] == 8
    if layout == "dense31":
        # The twin's stack-wide switches, moved to the block of the layers that have them.
        twins = {key: b["common"]["attention"][key] for key in ("qk_norm", "shift")}
        assert a["common"]["attention"]["gqa"] == twins == dict.fromkeys(twins, True)


@pytest.mark.parametrize("name", FOUR_GPUS)
def test_a_4gpu_twin_is_its_recipe_with_the_standard_parallel_settings(name):
    recipe, standard = FOUR_GPUS[name]
    a, b = _plain(_compose("gdn2", name)), _plain(_compose("gdn2", recipe))
    parallel = {
        "trainer.gradient_accumulation_steps",
        "trainer.distributed",
        "trainer.autocast_bf16",
        "infrastructure.slurm.gres",
    }
    if standard.startswith("ame"):
        parallel.add("trainer.mem_parallel_size")
    assert _differences(a, b) == parallel | SPEED | NAMES
    c = _plain(_compose("standard", standard))
    for path in parallel:
        ours, theirs = a, c
        for key in path.split("."):
            ours, theirs = ours[key], theirs[key]
        assert ours == theirs, path


@pytest.mark.parametrize("name", SMOKES)
def test_a_smoke_is_its_recipe_but_for_its_header(name):
    recipe, steps, warmup = SMOKES[name]
    cluster = name.rsplit("_", 1)[1]
    a, b = _plain(_compose("gdn2", name)), _plain(_compose("gdn2", recipe))
    different = {
        path
        for path in _differences(a, b)
        # The cluster's own: its paths, partition, account and shares.
        if not path.startswith(("cluster_switch.", "infrastructure.slurm."))
    }
    # The recipes are LEM's: a smoke elsewhere has another server and cemetery.
    moved = {"infrastructure.server", "infrastructure.cluster_cemetery_dir"}
    assert different == (moved if cluster != "lem" else set()) | {
        "infrastructure.script",
        "infrastructure.metric_logger.type",
        "infrastructure.metric_logger.name",
        "infrastructure.metric_logger.tags",
        "trainer.n_steps",
        "trainer.scheduler.warmup_steps",
        "trainer.checkpoint.resume",
        "trainer.checkpoint.requeue",
        "trainer.checkpoint.save.interval",
        "trainer.checkpoint.save.path",
        "trainer.checkpoint.save.export_path",
    } | ({"downstream.tasks"} if name != "smoke_gdn2_h12_entropy" else set())
    trainer = a["trainer"]
    assert (trainer["n_steps"], trainer["scheduler"]["warmup_steps"]) == (steps, warmup)
    assert a["infrastructure"]["metric_logger"]["type"] == "stdout"
    assert a["infrastructure"]["slurm"]["partition"] == PARTITIONS[cluster]
    # Only the first one saves, and it scores its export as every real run does.
    save, tasks = trainer["checkpoint"]["save"], a["downstream"]["tasks"]
    if name == "smoke_gdn2_h12_entropy":
        folder = "/storage_nvme_3/mstefaniak/gdn2_smoke/h12"
        assert os.path.dirname(save["path"]) == folder
        assert os.path.dirname(save["export_path"]) == folder
        assert (save["interval"], tasks) == (-1, "fast")
    else:
        assert (save["path"], save["export_path"], tasks) == (None, None, None)


def test_the_smokes_run_the_clusters_script_with_the_kernel_on_the_path():
    for name in SMOKES:
        cluster = name.rsplit("_", 1)[1]
        script = _plain(_compose("gdn2", name))["infrastructure"]["script"]
        base = _plain(_compose("_cluster", cluster))["infrastructure"]["script"]
        assert script == [
            *base,
            f'export PYTHONPATH="{PYLIBS[cluster]}"',
            "export TORCH_LOGS=recompiles",
        ]
