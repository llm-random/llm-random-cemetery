import logging
import math
import os

logger = logging.getLogger(__name__)


def create_batch_fingerprint(batch):
    def prefix_suffix_only(array, prefix=3, suffix=3):
        prefix_part = array[:prefix]
        suffix_part = array[-suffix:]
        result = prefix_part + suffix_part
        return result

    first_row = prefix_suffix_only(batch[0]).numpy().tolist()
    middle_row = prefix_suffix_only(batch[len(batch) // 2]).numpy().tolist()
    last_row = prefix_suffix_only(batch[-1]).numpy().tolist()

    return first_row + middle_row + last_row


def solve_config_lr(
    config_lr: float,
) -> tuple[
    float, float
]:  # The typed-config layer this once waited for exists now (src/definitions.py);
    # this stays here as the lr-convention solver the training code calls.
    ret_lr, ret_exp_lr = None, None
    if config_lr < 1.0:
        ret_lr = config_lr
        ret_exp_lr = -1 * math.log(config_lr) / math.log(2)
    if config_lr >= 1.0:
        # By convention a config learning_rate of n means 2**-n, so n *is* the exponent.
        # This used to read `ret_exp_lr = ret_exp_lr`, leaving it None on this branch --
        # which is the branch every config using the convention takes, so wandb recorded
        # exp_lr: None for those runs.
        ret_lr = 2**-config_lr
        ret_exp_lr = config_lr
    return ret_lr, ret_exp_lr


def git_commit(directory):
    """The commit checked out in `directory`, or None (not a repo, git missing).

    A cluster run's working directory is its experiment dir, a shallow clone of the
    snapshot branch run_exp.py pushed, so this names the code that ran.
    """
    import subprocess

    if not directory:
        return None
    try:
        result = subprocess.run(
            ["git", "-C", directory, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def isolate_triton_cache():
    """Give every rank its own Triton compile cache, on node-local storage.

    torch.compile hands each rank's generated kernels to Triton, which caches
    them under TRITON_CACHE_DIR -- defaulting to `$HOME/.triton/cache`. On a
    cluster that default is wrong twice over, and it fails *during compilation*,
    before step 1, so a job burns its allocation and produces nothing.

    Every rank writes the same cache keys at the same moment, and Triton
    publishes each entry with `os.replace(temp, final)`. That is atomic on a
    local filesystem and is not on NFS, so ranks tear each other's entries
    apart. Observed on lem, 2026-11-04, jobs 6236712 and 6236713 -- three
    different symptoms of the one race, none of which names its cause:

        FileNotFoundError [Errno 2]   another rank's rename removed the temp dir
        OSError [Errno 26]            "Text file busy" -- replacing a .so that a
                                      rank already has mapped
        ImportError ... Permission denied
                                      opening a half-written .so

    Worse, `$HOME` is shared across *jobs*, so two concurrent runs race as well,
    which is exactly how those two jobs died on separate nodes.

    So: node-local (TMPDIR, which Slurm points at per-job local disk; /tmp
    otherwise) and per-rank. Set before anything imports or invokes the
    compiler. Honours an explicit TRITON_CACHE_DIR if the operator set one.
    """
    if os.environ.get("TRITON_CACHE_DIR"):
        return
    base = os.environ.get("TMPDIR") or "/tmp"
    job = os.environ.get("SLURM_JOB_ID", "local")
    rank = os.environ.get("RANK", "0")
    cache_dir = os.path.join(base, f"triton-cache-{job}-rank{rank}")
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except OSError as exc:
        # Never fail a run over a cache directory; the default path may still
        # work on a single-rank job, which is the only case it is safe in.
        logger.warning(
            f"Could not create {cache_dir} ({exc}); leaving TRITON_CACHE_DIR unset."
        )
        return
    os.environ["TRITON_CACHE_DIR"] = cache_dir
    logger.info(f"TRITON_CACHE_DIR={cache_dir}")
