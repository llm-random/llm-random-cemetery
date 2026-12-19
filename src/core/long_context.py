"""Long-context evaluation of an export: what scripts/eval_context.py (B5) and
scripts/eval_probes.py (B6) of documents/notes/context_extension.md share.

**A model at another length.** `load_at_length` builds an export's model for a
`sequence_length` other than the one it trained at: the export's config with
`common.sequence_length` and the attention's `seq_len` set to it, and the weights
loaded strictly. Then, by the `Setting`:

- AME: `src.core.ame.extend_context` sets the slopes (as trained, or rebuilt for this
  length) and scales tau on the far heads. It runs in fp32, before the export's
  numerics are applied, as it does in training.
- dense: `rope_scaling` or `rope_base` go into the config, so that RoPE builds its
  tables with them.

A `Setting` with no option leaves the model as its export holds it.

**The long-document measures** (`score_windows`) read the windows of
`long_eval_<L>.u16` (scripts/build_long_docs.py), x_0 ... x_n with n = L - 1:

- the full pass: inputs x_0 ... x_{n-1}, a loss for every target x_1 ... x_n;
- for each short length S, the short pass: the inputs x_{n-S} ... x_{n-1} only;
- the scored targets are the last `scored`, x_{n-scored+1} ... x_n. Target x_t has t
  tokens of context in the full pass and t - (n - S) in a short pass: at 8k, with
  S = 2,048 and 1,024 targets scored, 7,169-8,192 and 1,025-2,048;
- a *far copy* is a scored target x_t whose pair (x_{t-1}, x_t) also ends at some
  j <= n - S, and at no j in [n - S + 1, t - 1]: the short pass cannot see that pair.
  A *near copy* is one whose pair ends at some j in [n - S + 1, t - 1];
- the loss by position bins the full pass by the input position p (the target is
  x_{p+1}, with p + 1 tokens of context).
"""

import copy
import dataclasses
import datetime
import json
import math
import os
import socket
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.core.ame import AMEAttention, extend_context
from src.core.export import LoadedExport, load_export, read_config
from src.core.holdout import eval_loader, holdout_ce
from src.core.model import RoPE
from src.core.utils import git_commit

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

POSITION_EDGES = (0, 256, 1024, 2048, 4096, 8192, 16384, 32768)

# The held-out set every 2k start model was scored on, as their eval loaders read
# it: FineWeb-Edu's held-out rows (holdout `eval`, seed 123), 8,192 rows of 2,049.
HOLDOUT_2K = {"sequence_length": 2049, "max_samples": 8192, "total_batch_size": 512}

SLOPES = ("trained", "rebuilt")


def _number(value) -> str:
    value = float(value)
    return str(int(value)) if value.is_integer() else f"{value:g}"


@dataclass(frozen=True)
class Setting:
    """How a model is set up at a length. The defaults leave the export as it is.

    AME: `slopes` "trained" keeps the slopes the export holds, "rebuilt" sets the
    ladder of the new length; `tau_scale` multiplies tau on the heads whose horizon
    in that ladder is at least `tau_min_horizon`. Dense: `rope_scaling` (a dict, as
    the config key takes it) and `rope_base`.
    """

    slopes: str = "trained"
    tau_scale: float = 1.0
    tau_min_horizon: Optional[float] = None
    rope_scaling: Optional[dict] = None
    rope_base: Optional[float] = None

    def __post_init__(self):
        if self.slopes not in SLOPES:
            raise ValueError(f"slopes must be one of {SLOPES}, got {self.slopes!r}")
        if not self.tau_scale > 0:
            raise ValueError(f"tau_scale must be positive, got {self.tau_scale}")
        if self.tau_scale != 1.0 and self.tau_min_horizon is None:
            raise ValueError("tau_scale needs tau_min_horizon: the heads it applies to")

    @property
    def ame_options(self) -> bool:
        return self.slopes != "trained" or self.tau_scale != 1.0

    @property
    def rope_options(self) -> bool:
        return self.rope_scaling is not None or self.rope_base is not None

    def tag(self, sequence_length: int, family: str) -> str:
        """The file name of this setting's results, e.g. `L8193.slopes-rebuilt.tau1.5-h2048`
        or `L8193.rope-linearx4`."""
        parts = [f"L{sequence_length}"]
        if family == "ame":
            parts.append(f"slopes-{self.slopes}")
            if self.tau_scale != 1.0:
                parts.append(
                    f"tau{_number(self.tau_scale)}-h{_number(self.tau_min_horizon)}"
                )
            return ".".join(parts)
        if self.rope_scaling is not None:
            scaling = self.rope_scaling
            parts.append(f"rope-{scaling['type']}x{_number(scaling['factor'])}")
        if self.rope_base is not None:
            parts.append(f"base{_number(self.rope_base)}")
        if len(parts) == 1:
            parts.append("rope-asis")
        return ".".join(parts)

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def config_at_length(config, sequence_length: int, setting: Setting = Setting()):
    """A copy of a run config with its model built for `sequence_length`."""
    config = copy.deepcopy(config)
    config.common.sequence_length = int(sequence_length)
    attention = config.model.encoder.block_fn.attention_fn
    attention.seq_len = int(sequence_length)
    if setting.rope_scaling is not None:
        attention.rope_scaling = dict(setting.rope_scaling)
    if setting.rope_base is not None:
        base = float(setting.rope_base)
        attention.rope_base = int(base) if base.is_integer() else base
    return config


def ame_layers(model):
    return [m for m in model.modules() if isinstance(m, AMEAttention)]


def ame_summary(model) -> list:
    """Every AME layer's horizons tau / m and tau, per head (extend_context's report)."""
    return [
        {
            "layer": index,
            "horizons": [round(h, 1) for h in layer.horizons().tolist()],
            "tau": [round(t, 4) for t in layer.tau.detach().float().cpu().tolist()],
        }
        for index, layer in enumerate(ame_layers(model))
    ]


def rope_summary(model) -> Optional[dict]:
    ropes = [m for m in model.modules() if isinstance(m, RoPE)]
    if not ropes:
        return None
    rope = ropes[0]
    llama3 = None
    if rope.apply_freq_scaling:
        llama3 = {
            "factor": rope.factor,
            "original_max_position_embeddings": rope.original_max_position_embeddings,
            "low_freq_factor": rope.low_freq_factor,
            "high_freq_factor": rope.high_freq_factor,
        }
    return {
        "layers": len(ropes),
        "length": rope.length,
        "base": rope.base,
        "linear_factor": rope.linear_factor,
        "llama3": llama3,
    }


@dataclass
class AtLength:
    """An export's model built for a length, with what was done to it."""

    loaded: LoadedExport
    family: str  # "ame" or "dense"
    sequence_length: int
    trained_length: int
    setting: Setting
    layers: object  # AME: ame_summary after the setting; dense: rope_summary

    @property
    def tag(self) -> str:
        return self.setting.tag(self.sequence_length, self.family)

    @property
    def run_id(self) -> Optional[str]:
        wandb = self.loaded.meta.get("wandb") or {}
        return wandb.get("run_id")

    def describe(self) -> dict:
        return {
            "family": self.family,
            "sequence_length": self.sequence_length,
            "trained_length": self.trained_length,
            "setting": self.setting.as_dict(),
            "numerics": self.loaded.numerics,
            "layers": self.layers,
        }


def load_at_length(
    folder: str,
    sequence_length: Optional[int] = None,
    setting: Setting = Setting(),
    device="cpu",
    numerics: str = "as_trained",
) -> AtLength:
    """An export's model built for `sequence_length` (default: its own), set up by
    `setting`. Raises when the setting does not fit the model's family."""
    own = read_config(folder)
    trained_length = int(own.common.sequence_length)
    length = int(sequence_length or trained_length)
    config = config_at_length(own, length, setting)
    found = {}

    def prepare(model):
        if ame_layers(model):
            if setting.rope_options:
                raise ValueError(
                    "an AME model has no RoPE: rope_scaling and rope_base are for "
                    "dense models"
                )
            if setting.ame_options:
                extend_context(
                    model,
                    rebuild_slopes=setting.slopes == "rebuilt",
                    far_tau_scale=setting.tau_scale,
                    far_tau_min_horizon=setting.tau_min_horizon,
                )
            found["family"] = "ame"
            found["layers"] = ame_summary(model)
        else:
            if setting.ame_options:
                raise ValueError(
                    "slopes and tau_scale are for AME models; this one has no AME layers"
                )
            found["family"] = "dense"
            found["layers"] = rope_summary(model)

    loaded = load_export(
        folder, device=device, numerics=numerics, config=config, prepare=prepare
    )
    return AtLength(
        loaded=loaded,
        family=found["family"],
        sequence_length=length,
        trained_length=trained_length,
        setting=setting,
        layers=found["layers"],
    )


# ---------------------------------------------------------------------------
# The long-document measures


def position_edges(n: int) -> list:
    """The bins of the loss by position for n inputs: [0, 256), [256, 1k), ...,
    the last one ending at n."""
    return [edge for edge in POSITION_EDGES if edge < n] + [n]


def copy_masks(window, short: int, scored: int):
    """(far, near): bool arrays over the scored targets x_{n-scored+1} ... x_n of a
    window x_0 ... x_n, for the short pass of `short` inputs (module docstring)."""
    x = np.asarray(window, dtype=np.int64)
    n = len(x) - 1
    if not 0 < scored <= short < n:
        raise ValueError(f"need 0 < scored <= short < n, got {scored}, {short}, {n}")
    # keys[i] is the pair (x_i, x_{i+1}), which ends at j = i + 1.
    keys = x[:-1] * 65536 + x[1:]
    order = np.argsort(keys, kind="stable")
    ordered = keys[order]
    same = ordered[1:] == ordered[:-1]
    previous = np.full(n, -1, dtype=np.int64)
    # Stable: equal keys keep their order, so this is the latest earlier one.
    previous[order[1:][same]] = order[:-1][same]
    index = np.arange(n - scored, n)  # the pairs ending at the scored targets
    first_seen = n - short + 1  # the first j whose pair the short pass sees
    near = previous[index] + 1 >= first_seen
    seen_before = np.isin(keys[index], keys[: n - short])  # ends at j <= n - S
    return seen_before & ~near, near


@torch.no_grad()
def token_losses(loaded: LoadedExport, tokens: torch.Tensor) -> np.ndarray:
    """The loss of every target of `tokens` [B, m]: inputs tokens[:, :-1], targets
    tokens[:, 1:]; fp32 cross-entropy from the logits, [B, m - 1] float64."""
    with loaded.forward_context():
        logits = loaded.model(tokens[:, :-1])
    targets = tokens[:, 1:]
    rows = [
        F.cross_entropy(logits[b].float(), targets[b], reduction="none")
        for b in range(tokens.shape[0])
    ]
    return torch.stack(rows).double().cpu().numpy()


def score_windows(
    loaded: LoadedExport,
    windows: np.ndarray,
    shorts: Sequence[int] = (2048,),
    scored: int = 1024,
    batch_size: int = 4,
    log=None,
) -> dict:
    """Per-target losses of the full and the short passes on the scored targets,
    the copy masks, and per-window sums for the loss by position.

    Returns arrays: `full` [W, scored]; per short length S `short_S` [W, scored],
    `far_S` and `near_S` (bool); `bin_sum` [W, bins] and `edges`.
    """
    count, length = windows.shape
    n = length - 1
    shorts = sorted({int(s) for s in shorts})
    if not shorts or not 0 < scored <= shorts[0] or shorts[-1] >= n:
        raise ValueError(
            f"need 0 < scored <= every short length < {n}: {scored}, {shorts}"
        )
    edges = position_edges(n)
    device = next(loaded.model.parameters()).device
    out = {
        "full": np.empty((count, scored), np.float32),
        "bin_sum": np.zeros((count, len(edges) - 1), np.float64),
        "edges": np.asarray(edges, np.int64),
    }
    for s in shorts:
        out[f"short_{s}"] = np.empty((count, scored), np.float32)
        out[f"far_{s}"] = np.zeros((count, scored), bool)
        out[f"near_{s}"] = np.zeros((count, scored), bool)
    loaded.model.eval()
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        block = np.asarray(windows[start:stop], dtype=np.int64)
        tokens = torch.from_numpy(block).to(device)
        full = token_losses(loaded, tokens)
        out["full"][start:stop] = full[:, n - scored :]
        for k in range(len(edges) - 1):
            out["bin_sum"][start:stop, k] = full[:, edges[k] : edges[k + 1]].sum(1)
        for s in shorts:
            part = token_losses(loaded, tokens[:, n - s :])
            out[f"short_{s}"][start:stop] = part[:, s - scored :]
            for b, row in enumerate(block):
                far, near = copy_masks(row, s, scored)
                out[f"far_{s}"][start + b] = far
                out[f"near_{s}"][start + b] = near
        if log is not None:
            log(stop, count)
    return out


def bootstrap_ci(numerator, denominator=None, resamples=2000, seed=0, level=0.95):
    """(estimate, low, high): the ratio of sums over documents, with a percentile
    bootstrap over them. Per-document `numerator` and `denominator` (default 1 each:
    the mean of per-document values)."""
    numerator = np.asarray(numerator, np.float64)
    denominator = (
        np.ones_like(numerator)
        if denominator is None
        else np.asarray(denominator, np.float64)
    )
    estimate = numerator.sum() / denominator.sum()
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(numerator), size=(resamples, len(numerator)))
    stats = numerator[index].sum(1) / denominator[index].sum(1)
    low, high = np.quantile(stats, [(1 - level) / 2, (1 + level) / 2])
    return float(estimate), float(low), float(high)


def _subset(gain, full, short, mask) -> dict:
    count = mask.sum(1).astype(np.float64)
    result = {"targets": int(mask.sum()), "share": float(mask.mean())}
    if result["targets"] == 0:
        return {
            **result,
            "gain": None,
            "gain_ci": None,
            "loss": None,
            "loss_short": None,
        }
    estimate, low, high = bootstrap_ci((gain * mask).sum(1), count)
    return {
        **result,
        "gain": estimate,
        "gain_ci": [low, high],
        "loss": float(full[mask].mean()),
        "loss_short": float(short[mask].mean()),
    }


def summarize(scores: dict) -> dict:
    """The measures of one model on the long-document set, from score_windows."""
    full = scores["full"].astype(np.float64)
    count, scored = full.shape
    loss, low, high = bootstrap_ci(full.mean(1))
    summary = {
        "windows": count,
        "scored_per_window": scored,
        "loss": loss,
        "loss_ci": [low, high],
        "short": {},
    }
    for key in sorted(k for k in scores if k.startswith("short_")):
        s = int(key[len("short_") :])
        short = scores[key].astype(np.float64)
        gain = short - full
        far, near = scores[f"far_{s}"], scores[f"near_{s}"]
        estimate, low, high = bootstrap_ci(gain.mean(1))
        summary["short"][str(s)] = {
            "loss": float(short.mean()),
            "gain": estimate,
            "gain_ci": [low, high],
            "far_copies": _subset(gain, full, short, far),
            "near_copies": _subset(gain, full, short, near),
            "rest": _subset(gain, full, short, ~(far | near)),
        }
    edges = scores["edges"]
    widths = np.diff(edges)
    summary["loss_by_position"] = [
        {
            "from": int(edges[k]),
            "to": int(edges[k + 1]),
            "loss": float(scores["bin_sum"][:, k].sum() / (count * widths[k])),
        }
        for k in range(len(widths))
    ]
    return summary


def _at_2k(
    loaded: LoadedExport, sequence_length: int, max_samples: int, total_batch_size: int
) -> LoadedExport:
    """The export with its eval loader set to the 2k set's rows, count and batch.
    On a 2k export that is its own eval loader, unchanged."""
    config = copy.deepcopy(loaded.config)
    loader = config.trainer.eval_dataloader
    loader.dataset.sequence_length = int(sequence_length)
    loader.dataset.max_samples = int(max_samples)
    loader.total_batch_size = int(total_batch_size)
    return dataclasses.replace(loaded, config=config)


def holdout_2k(
    loaded: LoadedExport,
    eval_path: Optional[str] = None,
    sequence_length: int = HOLDOUT_2K["sequence_length"],
    max_samples: int = HOLDOUT_2K["max_samples"],
    total_batch_size: int = HOLDOUT_2K["total_batch_size"],
) -> dict:
    """`holdout_ce` on the standard 2k held-out set, whatever length the run trained
    at (`_at_2k`)."""
    at_2k = _at_2k(loaded, sequence_length, max_samples, total_batch_size)
    return holdout_ce(at_2k, eval_path=eval_path)


@torch.no_grad()
def holdout_2k_rows(
    loaded: LoadedExport,
    eval_path: Optional[str] = None,
    sequence_length: int = HOLDOUT_2K["sequence_length"],
    max_samples: int = HOLDOUT_2K["max_samples"],
    total_batch_size: int = HOLDOUT_2K["total_batch_size"],
    chunk_rows: int = 32,
) -> np.ndarray:
    """The mean loss of every row of the 2k held-out set, in the loader's order, for
    paired comparisons between models (every row has the same number of targets, so
    their mean is the per-token mean)."""
    at_2k = _at_2k(loaded, sequence_length, max_samples, total_batch_size)
    loader = eval_loader(at_2k.config, eval_path)
    if getattr(loader.dataset, "max_samples", None) is None:
        raise ValueError("the 2k set must be capped (max_samples), or it never ends")
    device = next(loaded.model.parameters()).device
    loaded.model.eval()
    means = []
    for batch in loader:
        for chunk in batch.split(chunk_rows):
            means.append(token_losses(loaded, chunk.to(device)).mean(1))
    return np.concatenate(means)


# ---------------------------------------------------------------------------
# Records: <out>/<W&B id>/<tag><suffix>


def code_commit() -> str:
    for source in (
        lambda: os.environ.get("CODE_COMMIT"),
        lambda: open(os.path.join(REPO_ROOT, "CODE_COMMIT")).read().strip(),
        lambda: git_commit(REPO_ROOT),
    ):
        try:
            value = source()
        except OSError:
            value = None
        if value:
            return value
    return "unknown"


def provenance() -> dict:
    device = None
    if torch.cuda.is_available():
        device = torch.cuda.get_device_name(0)
    return {
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "code_commit": code_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "host": socket.gethostname(),
        "gpu": device,
    }


def _plain(value):
    """JSON-safe: numpy scalars to Python, NaN to None."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def merge_record(path: str, identity: dict, part: str, value: dict) -> dict:
    """Write `value` under `part` into the JSON record at `path`, keeping its other
    parts. The record's `identity` (the export, the length, the setting) must match
    what is there already."""
    record = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            record = json.load(f)
        for key, expected in _plain(identity).items():
            if key in record and record[key] != expected:
                raise ValueError(
                    f"{path} holds {key}={record[key]!r}, not {expected!r}: "
                    "another model or setting under the same tag"
                )
    record.update(_plain(identity))
    record[part] = _plain(value)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    os.replace(temporary, path)
    return record
