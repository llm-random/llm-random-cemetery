"""The long-context measures of an export (documents/notes/context_extension.md, B5).

Builds the export's model for --sequence-length (default: its own), set up by the AME
options (--slopes, --tau-scale, --tau-min-horizon) or dense's (--rope-scaling,
--rope-base), loads the weights strictly and computes, with the export's numerics:

- with --data, on the long-document windows (long_eval_<L>.u16): the loss at L on
  the last --scored targets, the gain from context over each --short pass, the far
  and near copies, and the loss by position (src/core/long_context.py);
- with --holdout2k, `holdout_ce` on the standard 2k held-out set, scored by the
  model as set up here, and every row's mean loss (<tag>.holdout2k.npz), for
  paired comparisons.

Writes <out>/<W&B id>/<tag>.json (one part per measure, merged with what is there)
and, for the long documents, <tag>.npz with the per-target losses and masks that
scripts/context_tables.py bootstraps over. <tag> names the length and setting, e.g.
L8193.slopes-rebuilt.tau1.5-h2048 or L8193.rope-linearx4.

    python scripts/eval_context.py --export <export> --out <D>/eval \\
        --sequence-length 8193 --data <D>/data/long_eval_8193.u16 \\
        --slopes rebuilt --tau-scale 1.5 --tau-min-horizon 2048 --holdout2k
"""

import argparse
import json
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.core.export import NUMERICS  # noqa: E402
from src.core.long_context import (  # noqa: E402
    HOLDOUT_2K,
    Setting,
    holdout_2k,
    holdout_2k_rows,
    load_at_length,
    merge_record,
    provenance,
    score_windows,
    summarize,
)


def setting_from(args) -> Setting:
    return Setting(
        slopes=args.slopes,
        tau_scale=args.tau_scale,
        tau_min_horizon=args.tau_min_horizon,
        rope_scaling=json.loads(args.rope_scaling) if args.rope_scaling else None,
        rope_base=args.rope_base,
    )


def add_model_arguments(parser):
    """The options that say which model, at which length and set up how; shared
    with scripts/eval_probes.py."""
    parser.add_argument("--export", required=True)
    parser.add_argument("--out", required=True, help="results go to <out>/<W&B id>/")
    parser.add_argument(
        "--sequence-length", type=int, help="build the model for rows of this length"
    )
    parser.add_argument("--slopes", default="trained", choices=("trained", "rebuilt"))
    parser.add_argument("--tau-scale", type=float, default=1.0)
    parser.add_argument("--tau-min-horizon", type=float)
    parser.add_argument(
        "--rope-scaling", help='JSON, e.g. \'{"type": "linear", "factor": 4}\''
    )
    parser.add_argument("--rope-base", type=float)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--numerics", default="as_trained", choices=NUMERICS)
    parser.add_argument("--id", help="the folder name, if the export has no W&B id")
    parser.add_argument("--tag", help="the file name, if not the setting's own")


def open_model(args):
    at = load_at_length(
        args.export,
        args.sequence_length,
        setting_from(args),
        device=args.device,
        numerics=args.numerics,
    )
    run_id = args.id or at.run_id
    if not run_id:
        raise SystemExit("the export names no W&B run: pass --id")
    tag = args.tag or at.tag
    identity = {"export": os.path.abspath(args.export), "run_id": run_id, "tag": tag}
    identity.update(
        {k: v for k, v in at.describe().items() if k in ("family", "sequence_length")}
    )
    identity["setting"] = at.setting.as_dict()
    return at, os.path.join(args.out, run_id), tag, identity


def read_windows(path, length):
    windows = np.memmap(path, dtype=np.uint16, mode="r")
    if windows.size % length:
        raise SystemExit(f"{path}: {windows.size} tokens are not rows of {length}")
    return windows.reshape(-1, length)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_model_arguments(parser)
    parser.add_argument("--data", help="long_eval_<L>.u16, L = the model's length")
    parser.add_argument(
        "--short", type=int, action="append", help="short-pass inputs (default 2048)"
    )
    parser.add_argument("--scored", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-windows", type=int, help="the first N, for a quick look")
    parser.add_argument("--holdout2k", action="store_true")
    parser.add_argument("--holdout-eval-path", help="the 2k set, if not where it was")
    parser.add_argument(
        "--holdout-sequence-length", type=int, default=HOLDOUT_2K["sequence_length"]
    )
    parser.add_argument(
        "--holdout-samples", type=int, default=HOLDOUT_2K["max_samples"]
    )
    parser.add_argument(
        "--holdout-batch", type=int, default=HOLDOUT_2K["total_batch_size"]
    )
    args = parser.parse_args(argv)
    if not args.data and not args.holdout2k:
        parser.error("nothing to do: give --data, --holdout2k or both")

    started = time.time()
    at, folder, tag, identity = open_model(args)
    print(f"{identity['run_id']} {tag}: {json.dumps(at.describe()['layers'])[:2000]}")
    record_path = os.path.join(folder, f"{tag}.json")
    merge_record(record_path, identity, "model", at.describe())

    if args.data:
        windows = read_windows(args.data, at.sequence_length)
        if args.max_windows:
            windows = windows[: args.max_windows]
        shorts = args.short or [2048]

        def log(done, total):
            if done == total or done % max(1, total // 10) < args.batch_size:
                print(f"  {done}/{total} windows, {time.time() - started:.0f} s")

        scores = score_windows(
            at.loaded, windows, shorts, args.scored, args.batch_size, log=log
        )
        rows_file = args.data[: -len(".u16")] + ".rows.npy"
        if os.path.exists(rows_file):
            scores["rows"] = np.load(rows_file)[: len(windows)]
        os.makedirs(folder, exist_ok=True)
        np.savez_compressed(os.path.join(folder, f"{tag}.npz"), **scores)
        summary = summarize(scores)
        summary["data"] = os.path.abspath(args.data)
        summary["elapsed_s"] = round(time.time() - started, 1)
        summary.update(provenance())
        merge_record(record_path, identity, "long", summary)
        short = summary["short"][str(min(shorts))]
        print(
            f"loss {summary['loss']:.4f}  gain {short['gain']:.4f}  "
            f"far copies {short['far_copies']['gain']}"
        )

    if args.holdout2k:
        began = time.time()
        record = holdout_2k(
            at.loaded,
            eval_path=args.holdout_eval_path,
            sequence_length=args.holdout_sequence_length,
            max_samples=args.holdout_samples,
            total_batch_size=args.holdout_batch,
        )
        record["logged_final_ce"] = at.loaded.meta.get("final_ce")
        rows = holdout_2k_rows(
            at.loaded,
            eval_path=args.holdout_eval_path,
            sequence_length=args.holdout_sequence_length,
            max_samples=args.holdout_samples,
            total_batch_size=args.holdout_batch,
        )
        os.makedirs(folder, exist_ok=True)
        np.savez_compressed(os.path.join(folder, f"{tag}.holdout2k.npz"), rows=rows)
        record["rows"] = int(len(rows))
        record["rows_mean"] = float(rows.mean())
        record["elapsed_s"] = round(time.time() - began, 1)
        record.update(provenance())
        merge_record(record_path, identity, "holdout2k", record)
        print(
            f"holdout2k {record['holdout_ce']:.5f} "
            f"(as logged {record['final_ce_as_logged']:.5f})"
        )
    print(f"wrote {record_path}")


if __name__ == "__main__":
    main()
