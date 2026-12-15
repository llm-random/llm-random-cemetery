"""main.py runs for the continuation tests: to completion, or killed mid-run.

Killing is SIGKILL, the way a node failure or an OOM kill ends a job: no handler runs,
nothing is flushed. `stop_after` is a regex on the run's merged output; the process is
killed on the first matching line, so a test can stop a run right after a given
checkpoint completes ("Checkpoint complete: .../step_6") or after a given step.
"""

import os
import re
import signal
import subprocess
import sys
import threading

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main_py(
    overrides,
    stop_after=None,
    timeout=900,
    env=None,
    check=True,
    logger="stdout",
    sig=signal.SIGKILL,
    cwd=None,
    ranks=1,
):
    """Run main.py on tiny_local with `overrides`; return (returncode, output).

    With `stop_after`, the process gets `sig` on the first matching line: SIGKILL
    ends it there; another signal (SIGUSR1, SIGTERM) lets it react, and the output
    is read on to its end. `cwd` runs it elsewhere than the repo root -- a folder
    holding `data` and `data_eval` (see `scratch_dir`) -- so files it writes in its
    working directory stay out of the repo.
    """
    from conftest import free_port

    environment = {
        **os.environ,
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(free_port()),
        "PYTHONUNBUFFERED": "1",
        **(env or {}),
    }
    launcher = [sys.executable, "-W", "ignore"]
    if ranks > 1:
        # Several CPU ranks over gloo: torchrun, and main.py's NANO_CPU_GLOO opt-in.
        launcher += [
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={ranks}",
        ]
        environment["NANO_CPU_GLOO"] = "1"
    command = [
        *launcher,
        os.path.join(REPO_ROOT, "main.py"),
        "--config-path",
        os.path.join(REPO_ROOT, "configs"),
        "--config-name",
        "tiny_local",
        f"infrastructure.metric_logger.type={logger}",
        *overrides,
    ]
    if stop_after is None:
        process = subprocess.Popen(
            command,
            cwd=cwd or REPO_ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except BaseException:
            # Too slow, or the test session was interrupted. subprocess.run would kill
            # the launcher alone, and torchrun's workers would train on unseen.
            kill_tree(process.pid)
            process.communicate()
            raise
        output = stdout + stderr
        if check:
            assert process.returncode == 0, output[-4000:]
        return process.returncode, output

    pattern = re.compile(stop_after)
    process = subprocess.Popen(
        command,
        cwd=cwd or REPO_ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        # Its own process group, so a kill takes torchrun's workers along.
        start_new_session=True,
    )
    # Reading the output has no timeout of its own: the watchdog ends a run that hangs.
    watchdog = threading.Timer(timeout, kill_tree, [process.pid])
    watchdog.start()
    lines, sent = [], False
    try:
        for line in process.stdout:
            lines.append(line)
            if not sent and pattern.search(line):
                if sig == signal.SIGKILL:
                    kill_tree(process.pid)
                else:
                    process.send_signal(sig)
                sent = True
                if sig == signal.SIGKILL:
                    break
        process.wait(timeout=timeout)
    except BaseException:
        kill_tree(process.pid)
        raise
    finally:
        watchdog.cancel()
    output = "".join(lines)
    assert pattern.search(
        output
    ), f"the run ended before {stop_after!r}:\n{output[-4000:]}"
    return process.returncode, output


def descendants(pid):
    """Every process below `pid`, from /proc (children of children included)."""
    found = []
    try:
        with open(f"/proc/{pid}/task/{pid}/children") as f:
            children = [int(child) for child in f.read().split()]
    except OSError:
        children = []
    for child in children:
        found += [child, *descendants(child)]
    return found


def kill_tree(pid):
    """SIGKILL a process and everything below it, as a node failure would.

    Killing torchrun's process group is not enough: torch elastic starts every
    worker in a session of its own (start_new_session=True), so the workers would
    train on unseen. Slurm kills a job's whole cgroup, so real jobs do not need
    this; the tests do."""
    for victim in [*descendants(pid), pid]:
        try:
            os.kill(victim, signal.SIGKILL)
        except ProcessLookupError:
            pass


def losses_by_step(output, metric="train/loss"):
    """step -> value string of `metric`, from rank 0's stdout metric logger."""
    found = {}
    for line in output.splitlines():
        match = re.search(
            r"\[device:0\] step:(\d+) .*-> " + re.escape(metric) + r": ([0-9.]+)", line
        )
        if match:
            found[int(match.group(1))] = match.group(2)
    return found


def scratch_dir(tmp_path):
    """A working directory for main.py outside the repo, with its data."""
    folder = tmp_path / "workdir"
    folder.mkdir()
    for name in ("data", "data_eval"):
        os.symlink(os.path.join(REPO_ROOT, name), folder / name)
    return str(folder)
