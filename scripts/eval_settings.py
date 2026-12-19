"""Several settings of one export through eval_context.py and eval_probes.py, in one
process (documents/notes/context_extension.md, S2 and the scoring of S3-S5).

Each --setting is the model options of one setting, as eval_context.py takes them;
an empty one is the export as it is. For each, in order: eval_context.py on the long
documents (and the 2k set with --holdout2k), then eval_probes.py with --probes.

    python scripts/eval_settings.py --export <export> --out <D>/eval \\
        --sequence-length 8193 --data <D>/data/long_eval_8193.u16 \\
        --token-counts <0tr5d8zk export>/token_counts.pt --holdout2k --probes \\
        --setting "--slopes trained" --setting "--slopes rebuilt" \\
        --setting "--slopes rebuilt --tau-scale 1.5 --tau-min-horizon 2048"
"""

import argparse
import os
import shlex
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_context  # noqa: E402
import eval_probes  # noqa: E402


def main(argv=None, tokenizer=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--export", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sequence-length", type=int, required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--token-counts")
    parser.add_argument("--holdout2k", action="store_true")
    parser.add_argument("--probes", action="store_true")
    parser.add_argument("--setting", action="append", default=[])
    parser.add_argument("--device")
    parser.add_argument(
        "--context-options", default="", help="more for eval_context.py, one string"
    )
    parser.add_argument(
        "--probe-options", default="", help="more for eval_probes.py, one string"
    )
    args = parser.parse_args(argv)
    if args.probes and not args.token_counts:
        parser.error("--probes needs --token-counts")

    common = [
        "--export",
        args.export,
        "--out",
        args.out,
        "--sequence-length",
        str(args.sequence_length),
        *(["--device", args.device] if args.device else []),
    ]
    for setting in args.setting or [""]:
        options = shlex.split(setting)
        began = time.time()
        print(f"== setting: {setting or '(as exported)'}", flush=True)
        eval_context.main(
            [
                *common,
                *options,
                "--data",
                args.data,
                *(["--holdout2k"] if args.holdout2k else []),
                *shlex.split(args.context_options),
            ]
        )
        if args.probes:
            eval_probes.main(
                [
                    *common,
                    *options,
                    "--data",
                    args.data,
                    "--token-counts",
                    args.token_counts,
                    *shlex.split(args.probe_options),
                ],
                tokenizer=tokenizer,
            )
        print(f"== done in {time.time() - began:.0f} s", flush=True)
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


if __name__ == "__main__":
    main()
