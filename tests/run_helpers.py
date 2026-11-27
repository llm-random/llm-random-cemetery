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
    command = [
        sys.executable,
        "-W",
        "ignore",
        os.path.join(REPO_ROOT, "main.py"),
        "--config-path",
        os.path.join(REPO_ROOT, "configs"),
        "--config-name",
        "tiny_local",
        f"infrastructure.metric_logger.type={logger}",
        *overrides,
    ]
    if stop_after is None:
        result = subprocess.run(
            command,
            cwd=cwd or REPO_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = result.stdout + result.stderr
        if check:
            assert result.returncode == 0, output[-4000:]
        return result.returncode, output

    pattern = re.compile(stop_after)
    process = subprocess.Popen(
        command,
        cwd=cwd or REPO_ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines, sent = [], False
    for line in process.stdout:
        lines.append(line)
        if not sent and pattern.search(line):
            process.send_signal(sig)
            sent = True
            if sig == signal.SIGKILL:
                break
    process.wait(timeout=timeout)
    output = "".join(lines)
    assert pattern.search(
        output
    ), f"the run ended before {stop_after!r}:\n{output[-4000:]}"
    return process.returncode, output


def losses_by_step(output):
    """step -> train loss string, from the stdout metric logger."""
    found = {}
    for line in output.splitlines():
        match = re.search(r"step:(\d+) .*-> train/loss: ([0-9.]+)", line)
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
