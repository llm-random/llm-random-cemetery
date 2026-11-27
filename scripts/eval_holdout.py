"""Holdout cross-entropy of an export, computed like Trainer.final_eval.

documents/notes/ame_inference_plan.md, P0 step 4. Prints a JSON record with
`final_ce_as_logged` (the trainer's arithmetic replayed, comparable with the run's
logged final_ce) and `holdout_ce` (the float64 per-token mean); --out also writes it.

    python scripts/eval_holdout.py --export <exp dir>/export/<job>/<task>/step_<s>
"""

import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import torch  # noqa: E402

from src.core.export import NUMERICS, load_export  # noqa: E402
from src.core.holdout import holdout_ce  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--export", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--numerics", default="as_trained", choices=NUMERICS)
    parser.add_argument(
        "--eval-path", help="the eval data, if not where the run read it"
    )
    parser.add_argument(
        "--max-samples", type=int, help="fewer samples, for a quick look"
    )
    parser.add_argument("--world-size", type=int, help="the GPU count to replay")
    parser.add_argument("--out", help="also write the JSON record here")
    args = parser.parse_args(argv)

    loaded = load_export(args.export, device=args.device, numerics=args.numerics)
    record = holdout_ce(
        loaded,
        eval_path=args.eval_path,
        max_samples=args.max_samples,
        world_size=args.world_size,
    )
    record["export"] = os.path.abspath(args.export)
    record["logged_final_ce"] = loaded.meta.get("final_ce")
    if record["logged_final_ce"] is not None:
        record["gap"] = record["final_ce_as_logged"] - record["logged_final_ce"]
    text = json.dumps(record, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
