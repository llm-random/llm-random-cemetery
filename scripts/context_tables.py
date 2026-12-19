"""The tables of documents/notes/context_extension.md from <D>/eval (B7).

Reads what scripts/eval_context.py and scripts/eval_probes.py wrote, one model and
setting per `<run>:<tag>` (the W&B id and the file name, e.g.
`0tr5d8zk:L8193.slopes-rebuilt.tau1.5-h2048`), and prints markdown:

- `rows A B ...`: one row per entry, the columns of R2 and R4: the loss at 8k, the
  gain from context and the far copies (each with its 95% CI), the near copies, the
  loss at 2k, the loss by position, downstream `fast` (mean; LAMBADA) read from the
  export, and the largest distance (P1, P2a, P2b) or context (P3) each probe passes.
- `compare A B`: A - B, paired on the same documents: the loss at 8k, the gain, the
  far and near copies, the loss at 2k (paired on rows), the gap at 8k minus the gap
  at 2k, and the ratios R = gain(A) / gain(B) and the same for far copies (table 4).
- `settings --runs R1 R2 R3 --tags T1 T2 ...`: table 1, the AME start setting: each
  setting's loss at 8k and far-copy gain averaged over the runs, its difference to
  the best with a CI, and the rule's pick.

Every CI is a percentile bootstrap over documents (or 2k rows): 2,000 resamples,
seed 0. A loss difference counts when it exceeds --band (0.022, AME's seed band at
h12) and its CI excludes 0; a gain difference when its CI excludes 0 and it exceeds
the LR band, which this script does not know: it prints the numbers.
"""

import argparse
import glob
import json
import os
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from src.core.long_context import bootstrap_ci  # noqa: E402

RESAMPLES = 2000
SEED = 0
FAST = (
    "hellaswag_0shot",
    "arc_easy_0shot",
    "lambada_openai_0shot",
    "piqa_0shot",
    "sciq_0shot",
    "blimp_0shot",
    "arc_easy_5shot",
    "sciq_5shot",
)


@dataclass
class Entry:
    run: str
    tag: str
    record: dict
    arrays: Optional[dict]
    probes: dict
    rows_2k: Optional[np.ndarray]

    @property
    def name(self):
        return f"{self.run}:{self.tag}"

    def short(self):
        """The shortest short pass scored: the gain from context."""
        keys = [int(k[len("short_") :]) for k in self.arrays if k.startswith("short_")]
        return min(keys)

    def gain(self, s=None):
        s = s or self.short()
        return self.arrays[f"short_{s}"].astype(np.float64) - self.full()

    def full(self):
        return self.arrays["full"].astype(np.float64)


def load(eval_dir, name):
    run, _, tag = name.partition(":")
    if not tag:
        raise SystemExit(f"{name}: give <run>:<tag>")
    base = os.path.join(eval_dir, run, tag)
    record = {}
    if os.path.exists(base + ".json"):
        with open(base + ".json", encoding="utf-8") as f:
            record = json.load(f)
    arrays = None
    if os.path.exists(base + ".npz"):
        with np.load(base + ".npz") as data:
            arrays = {key: data[key] for key in data.files}
    probes = {}
    if os.path.exists(base + ".probes.json"):
        with open(base + ".probes.json", encoding="utf-8") as f:
            probes = json.load(f)
    rows_2k = None
    if os.path.exists(base + ".holdout2k.npz"):
        with np.load(base + ".holdout2k.npz") as data:
            rows_2k = data["rows"]
    if not (record or arrays is not None or probes):
        raise SystemExit(f"{name}: nothing under {base}.*")
    return Entry(run, tag, record, arrays, probes, rows_2k)


def every_entry(eval_dir):
    names = []
    for path in sorted(glob.glob(os.path.join(eval_dir, "*", "*.json"))):
        if path.endswith(".probes.json"):
            continue
        run = os.path.basename(os.path.dirname(path))
        names.append(f"{run}:{os.path.basename(path)[: -len('.json')]}")
    return names


def ci(estimate, low, high, digits=4):
    return f"{estimate:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def value(x, digits=4):
    return "" if x is None else f"{x:.{digits}f}"


def counts(estimate, low, high, band):
    return abs(estimate) > band and (low > 0 or high < 0)


def excludes_zero(low, high):
    return low > 0 or high < 0


def downstream(record):
    """(mean of the fast suite, LAMBADA) from the export's records, or Nones."""
    export = record.get("export")
    if not export:
        return None, None
    values = {}
    for name in FAST:
        path = os.path.join(export, "downstream", f"{name}.json")
        try:
            with open(path, encoding="utf-8") as f:
                values[name] = json.load(f)["value"]
        except (OSError, ValueError, KeyError):
            pass
    mean = sum(values.values()) / len(FAST) if len(values) == len(FAST) else None
    return mean, values.get("lambada_openai_0shot")


def probe_cell(probes, probe):
    part = probes.get(probe)
    if not part:
        return ""
    largest = part.get("largest_passed")
    return "none" if largest is None else str(largest)


# ---------------------------------------------------------------------------
# rows


def row(entry):
    cells = [entry.run, entry.tag]
    long = entry.record.get("long")
    if entry.arrays is not None and long:
        s = entry.short()
        measures = long["short"][str(s)]
        far = measures["far_copies"]
        near = measures["near_copies"]
        cells += [
            ci(long["loss"], *long["loss_ci"]).lstrip("+"),
            ci(measures["gain"], *measures["gain_ci"]),
            ci(far["gain"], *far["gain_ci"]) if far["gain"] is not None else "",
            value(near["gain"]),
            " / ".join(value(b["loss"], 3) for b in long["loss_by_position"]),
        ]
    else:
        cells += ["", "", "", "", ""]
    holdout = entry.record.get("holdout2k") or {}
    cells.append(value(holdout.get("holdout_ce")))
    mean, lambada = downstream(entry.record)
    cells.append("" if mean is None else f"{mean:.4f}; {value(lambada)}")
    cells += [probe_cell(entry.probes, p) for p in ("P1", "P2a", "P2b", "P3")]
    return "| " + " | ".join(cells) + " |"


ROW_HEADER = (
    "| Run | Setting | Loss at 8k | Gain from context | Far copies | Near copies | "
    "Loss by position | Loss at 2k | Downstream fast (mean; LAMBADA) | P1 | P2a | "
    "P2b | P3 |\n|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|"
)


# ---------------------------------------------------------------------------
# compare


def _same_documents(a, b):
    if a.arrays is None or b.arrays is None:
        raise SystemExit("compare needs the long-document scores of both")
    s = a.short()
    if b.short() != s or a.arrays["full"].shape != b.arrays["full"].shape:
        raise SystemExit("the two were not scored on the same windows and passes")
    for kind in ("far", "near"):
        if not np.array_equal(a.arrays[f"{kind}_{s}"], b.arrays[f"{kind}_{s}"]):
            raise SystemExit(f"the {kind}-copy masks differ: not the same windows")
    return s


def bootstrap_ratio(num_a, num_b, den=None, resamples=RESAMPLES, seed=SEED):
    """(sum num_a / sum den) / (sum num_b / sum den) over resampled documents."""
    num_a, num_b = np.asarray(num_a, float), np.asarray(num_b, float)
    estimate = num_a.sum() / num_b.sum()
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(num_a), size=(resamples, len(num_a)))
    stats = num_a[index].sum(1) / num_b[index].sum(1)
    low, high = np.quantile(stats, [0.025, 0.975])
    return float(estimate), float(low), float(high)


def gap_difference(a_full, b_full, a_rows, b_rows, resamples=RESAMPLES, seed=SEED):
    """(A - B at 8k) - (A - B at 2k): documents and rows resampled independently."""
    d8 = a_full.mean(1) - b_full.mean(1)
    d2 = np.asarray(a_rows, float) - np.asarray(b_rows, float)
    estimate = d8.mean() - d2.mean()
    rng = np.random.default_rng(seed)
    i8 = rng.integers(0, len(d8), size=(resamples, len(d8)))
    i2 = rng.integers(0, len(d2), size=(resamples, len(d2)))
    stats = d8[i8].mean(1) - d2[i2].mean(1)
    low, high = np.quantile(stats, [0.025, 0.975])
    return float(estimate), float(low), float(high)


def compare_2k(a, b, band):
    """A - B on the 2k set alone, paired on its rows: for a control's 2k score
    (`L2049.*`, which has no long-document scores) against its extension or its
    start model."""
    if a.rows_2k is None or b.rows_2k is None:
        raise SystemExit("compare needs the long-document scores of both")
    if len(a.rows_2k) != len(b.rows_2k):
        raise SystemExit("the 2k scores have different numbers of rows")
    loss_2k = bootstrap_ci(a.rows_2k - b.rows_2k)
    return "\n".join(
        [
            f"A = {a.name}",
            f"B = {b.name}",
            "",
            "| Measure | A | B | A - B [95% CI] | Counts |",
            "|---|---:|---:|---:|---|",
            f"| Loss at 2k | {value(a.rows_2k.mean())} | {value(b.rows_2k.mean())} | "
            f"{ci(*loss_2k)} | {'yes' if counts(*loss_2k, band) else 'no'} |",
        ]
    )


def compare(a, b, band):
    if a.arrays is None or b.arrays is None:
        return compare_2k(a, b, band)
    s = _same_documents(a, b)
    far, near = a.arrays[f"far_{s}"], a.arrays[f"near_{s}"]
    full_a, full_b = a.full(), b.full()
    gain_a, gain_b = a.gain(s), b.gain(s)
    lines = [
        f"A = {a.name}",
        f"B = {b.name}",
        "",
        "| Measure | A | B | A - B [95% CI] | Counts |",
        "|---|---:|---:|---:|---|",
    ]

    def add(name, va, vb, interval, rule):
        lines.append(
            f"| {name} | {value(va)} | {value(vb)} | {ci(*interval)} | {rule} |"
        )

    loss = bootstrap_ci(full_a.mean(1) - full_b.mean(1))
    add(
        "Loss at 8k",
        full_a.mean(),
        full_b.mean(),
        loss,
        "yes" if counts(*loss, band) else "no",
    )
    gain = bootstrap_ci(gain_a.mean(1) - gain_b.mean(1))
    add(
        f"Gain from context (over {s})",
        gain_a.mean(),
        gain_b.mean(),
        gain,
        "CI excludes 0" if excludes_zero(*gain[1:]) else "CI includes 0",
    )
    for kind, mask in (("Far copies", far), ("Near copies", near)):
        if mask.any():
            interval = bootstrap_ci(((gain_a - gain_b) * mask).sum(1), mask.sum(1))
            add(
                kind,
                gain_a[mask].mean(),
                gain_b[mask].mean(),
                interval,
                "CI excludes 0" if excludes_zero(*interval[1:]) else "CI includes 0",
            )
    if a.rows_2k is not None and b.rows_2k is not None:
        if len(a.rows_2k) != len(b.rows_2k):
            raise SystemExit("the 2k scores have different numbers of rows")
        loss_2k = bootstrap_ci(a.rows_2k - b.rows_2k)
        add(
            "Loss at 2k",
            a.rows_2k.mean(),
            b.rows_2k.mean(),
            loss_2k,
            "yes" if counts(*loss_2k, band) else "no",
        )
        gap = gap_difference(full_a, full_b, a.rows_2k, b.rows_2k)
        lines.append(
            f"| Gap at 8k minus gap at 2k | | | {ci(*gap)} | "
            f"{'yes' if counts(*gap, band) else 'no'} |"
        )
    ratio = bootstrap_ratio(gain_a.mean(1), gain_b.mean(1))
    lines.append(f"| R = gain(A) / gain(B) | | | {ci(*ratio, digits=3)} | |")
    if far.any():
        far_ratio = bootstrap_ratio((gain_a * far).sum(1), (gain_b * far).sum(1))
        lines.append(f"| R for far copies | | | {ci(*far_ratio, digits=3)} | |")
    for probe in ("P1", "P2a", "P2b"):
        pa, pb = a.probes.get(probe), b.probes.get(probe)
        if pa and pb:
            key = "accuracy" if probe == "P1" else "hits"
            cells = [
                f"{d}: {pa['by_distance'][d][key]:.2f} / {pb['by_distance'][d][key]:.2f}"
                for d in pa["by_distance"]
                if d in pb["by_distance"]
            ]
            lines.append(f"| {probe} (A / B) | | | {'; '.join(cells)} | |")
    pa, pb = a.probes.get("P3"), b.probes.get("P3")
    if pa and pb:
        cells = [
            f"{c}: {pa['by_context'][c]['hits']:.2f} / {pb['by_context'][c]['hits']:.2f}"
            for c in pa["by_context"]
            if c in pb["by_context"]
        ]
        lines.append(f"| P3 (A / B) | | | {'; '.join(cells)} | |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# settings: table 1


def tau_factor(entry):
    setting = entry.record.get("setting") or {}
    return float(setting.get("tau_scale", 1.0))


def settings(eval_dir, runs, tags):
    """Table 1 over `runs`: per setting the loss at 8k and the far-copy gain, each
    averaged over the runs per document; differences to the best, and the pick."""
    per_tag = {}
    masks = None
    for tag in tags:
        entries = [load(eval_dir, f"{run}:{tag}") for run in runs]
        s = entries[0].short()
        loss = np.mean([e.full().mean(1) for e in entries], axis=0)
        gain = np.mean([e.gain(s) for e in entries], axis=0)
        far = entries[0].arrays[f"far_{s}"]
        for e in entries[1:]:
            _same_documents(entries[0], e)
        if masks is not None and not np.array_equal(masks, far):
            raise SystemExit("the settings were not scored on the same windows")
        masks = far
        per_tag[tag] = {
            "loss": loss,
            "far_num": (gain * far).sum(1),
            "tau": tau_factor(entries[0]),
        }
    far_den = masks.sum(1)
    best = min(tags, key=lambda t: per_tag[t]["loss"].mean())
    lines = [
        f"Runs: {', '.join(runs)}. Best loss at 8k: {best}",
        "",
        "| Setting | Loss at 8k | - best [95% CI] | Far-copy gain | - best's [95% CI] |",
        "|---|---:|---:|---:|---:|",
    ]
    level = []
    for tag in tags:
        p = per_tag[tag]
        d_loss = bootstrap_ci(p["loss"] - per_tag[best]["loss"])
        far_gain = p["far_num"].sum() / far_den.sum()
        d_far = bootstrap_ci(p["far_num"] - per_tag[best]["far_num"], far_den)
        if tag != best and not excludes_zero(*d_loss[1:]):
            level.append(tag)
        lines.append(
            f"| {tag} | {p['loss'].mean():.4f} | "
            f"{'' if tag == best else ci(*d_loss)} | {far_gain:.4f} | "
            f"{'' if tag == best else ci(*d_far)} |"
        )
    # Step 2: among the best and the settings level with it, the larger far-copy
    # gain; step 3: level on that too, the smaller tau factor.
    candidates = [best, *level]
    top = max(candidates, key=lambda t: per_tag[t]["far_num"].sum())
    tied = [
        t
        for t in candidates
        if t == top
        or not excludes_zero(
            *bootstrap_ci(per_tag[t]["far_num"] - per_tag[top]["far_num"], far_den)[1:]
        )
    ]
    pick = min(tied, key=lambda t: per_tag[t]["tau"])
    lines += [
        "",
        f"Level with the best (loss CI includes 0): {', '.join(level) or 'none'}",
        f"Largest far-copy gain among them: {top}; level with it: {', '.join(tied)}",
        f"Pick (table 1): {pick}",
    ]
    return "\n".join(lines), pick


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--eval", required=True, help="<D>/eval")
    parser.add_argument("--band", type=float, default=0.022)
    commands = parser.add_subparsers(dest="command", required=True)
    rows_parser = commands.add_parser("rows")
    rows_parser.add_argument("entries", nargs="*", help="<run>:<tag>; default all")
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("a")
    compare_parser.add_argument("b")
    settings_parser = commands.add_parser("settings")
    settings_parser.add_argument("--runs", nargs="+", required=True)
    settings_parser.add_argument("--tags", nargs="+", required=True)
    args = parser.parse_args(argv)

    if args.command == "rows":
        names = args.entries or every_entry(args.eval)
        print(ROW_HEADER)
        for name in names:
            print(row(load(args.eval, name)))
    elif args.command == "compare":
        print(compare(load(args.eval, args.a), load(args.eval, args.b), args.band))
    else:
        text, _ = settings(args.eval, args.runs, args.tags)
        print(text)


if __name__ == "__main__":
    main()
