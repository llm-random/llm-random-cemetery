"""Convert a training checkpoint into an export.

documents/notes/ame_inference_plan.md, "The converter". Reads every layout written
so far -- a backbone in one torch.save file or in DCP shards, AME banks inside it or
in per-rank sidecars -- and writes the export every analysis reads
(src/core/export.py). The source is never modified.

    python scripts/convert_checkpoint.py --checkpoint <exp dir>/checkpoint/<job>/<task>/step_<s> \
        --wandb ideas_cv/nano-ame/<run id>
    python scripts/convert_checkpoint.py --checkpoint <step dir> --config run.yaml --out <dir>

With --wandb the run's config and final_ce come from W&B; the key is read from the
environment (WANDB_API_KEY), never from the command line. The export goes to
<exp dir>/export/<job>/<task>/step_<s> unless --out says otherwise.
"""

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from omegaconf import OmegaConf  # noqa: E402

from src.core.export import config_container, convert_checkpoint  # noqa: E402


def from_wandb(path):
    """(config, final_ce, wandb ids) of a W&B run `entity/project/run_id`."""
    import wandb

    run = wandb.Api().run(path)
    config = {key: value for key, value in run.config.items() if key != "_wandb"}
    entity, project, run_id = path.split("/")
    return (
        config,
        run.summary.get("final_ce"),
        {"entity": entity, "project": project, "run_id": run_id},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True, help="a step_<s> folder")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="the run's resolved config, as YAML")
    source.add_argument("--wandb", help="the run on W&B: entity/project/run_id")
    parser.add_argument("--out", help="the export folder (default: in the exp dir)")
    parser.add_argument(
        "--final-ce", type=float, help="with --config: the run's final_ce"
    )
    parser.add_argument(
        "--world-size", type=int, help="the GPU count, when not on record"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    if args.wandb:
        config, final_ce, wandb_ids = from_wandb(args.wandb)
        config_from = f"wandb:{args.wandb}"
    else:
        config = config_container(OmegaConf.load(args.config))
        final_ce, wandb_ids = args.final_ce, None
        config_from = f"file:{os.path.abspath(args.config)}"

    folder = convert_checkpoint(
        args.checkpoint,
        config,
        out=args.out,
        final_ce=final_ce,
        wandb=wandb_ids,
        world_size=args.world_size,
        config_from=config_from,
        overwrite=args.overwrite,
    )
    print(folder)


if __name__ == "__main__":
    main()
