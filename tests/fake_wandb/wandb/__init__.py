"""A file-backed stand-in for wandb, for the continuation tests (no network).

documents/notes/ame_inference_plan.md, R3. Put tests/fake_wandb first on PYTHONPATH
and set FAKE_WANDB_DIR; every run is a JSON file there. History follows W&B's rules
as the tests rely on them:

- `log(data, step=s)` without commit merges into row s, which is written once a
  higher step arrives or `log(..., commit=True)` / `finish()` is called;
- a step below the run's current one is dropped, as W&B drops it;
- `commit=True` writes the pending row and moves past it;
- `init(id=..., resume="allow")` reopens a run where its history ends;
- `init(id=..., resume_from="<id>?_step=k")` cuts the history after row k (rewind).

A row is on disk only once written, so a SIGKILLed job loses its pending row, as a
real one does. Every init call is appended to init_calls.jsonl for the tests.
"""

import atexit
import json
import os
import uuid


def _dir():
    path = os.environ["FAKE_WANDB_DIR"]
    os.makedirs(path, exist_ok=True)
    return path


def _path(run_id):
    return os.path.join(_dir(), f"{run_id}.json")


class _Config(dict):
    def __init__(self, run, values):
        super().__init__(values)
        self._run = run

    def update(self, values=None, allow_val_change=False, **kwargs):
        super().update(values or {}, **kwargs)
        self._run._save()


class Run:
    def __init__(self, run_id, entity, project, name, state):
        self.id = run_id
        self.entity = entity
        self.project = project
        self.name = name
        self._rows = {int(k): v for k, v in state.get("rows", {}).items()}
        self._step = max(self._rows) + 1 if self._rows else 0
        self._pending = None
        self._pending_step = None
        self.config = _Config(self, state.get("config", {}))
        self._finished = False
        atexit.register(self.finish)

    @property
    def step(self):
        return self._step

    def _save(self):
        with open(_path(self.id) + ".tmp", "w") as f:
            json.dump({"rows": self._rows, "config": dict(self.config)}, f)
        os.replace(_path(self.id) + ".tmp", _path(self.id))

    def _write_pending(self):
        if self._pending is not None:
            self._rows[self._pending_step] = self._pending
            self._step = self._pending_step + 1
            self._pending, self._pending_step = None, None
            self._save()

    def log(self, data, step=None, commit=None):
        if step is None:
            step = self._pending_step if self._pending is not None else self._step
            if commit is None:
                commit = True
        if step < self._step:
            return  # W&B drops a step below the current one
        if self._pending is not None and step > self._pending_step:
            self._write_pending()
        if data or self._pending is None:
            if self._pending is None:
                self._pending, self._pending_step = {}, step
            self._pending.update(data)
        if commit:
            if self._pending is not None and not self._pending:
                self._pending, self._pending_step = None, None
            self._write_pending()

    def finish(self):
        if not self._finished:
            self._write_pending()
            self._finished = True


def init(
    entity=None,
    project=None,
    name=None,
    tags=None,
    id=None,
    resume=None,
    resume_from=None,
    config=None,
    **kwargs,
):
    call = {"id": id, "resume": resume, "resume_from": resume_from, "name": name}
    with open(os.path.join(_dir(), "init_calls.jsonl"), "a") as f:
        f.write(json.dumps(call) + "\n")
    if resume_from is not None:
        if resume is not None:
            raise ValueError("resume and resume_from cannot be used together")
        run_id, step = resume_from.split("?_step=")
        if id is not None and id != run_id:
            raise ValueError("id must match resume_from")
        state = json.load(open(_path(run_id)))
        state["rows"] = {k: v for k, v in state["rows"].items() if int(k) <= int(step)}
    else:
        run_id = id or uuid.uuid4().hex[:8]
        state = json.load(open(_path(run_id))) if os.path.exists(_path(run_id)) else {}
    run = Run(run_id, entity, project, name, state)
    if config:
        run.config.update(config)
    run._save()
    return run


def define_metric(*args, **kwargs):
    return None


class Api:
    def run(self, path):
        run_id = path.split("/")[-1]
        rows = json.load(open(_path(run_id)))["rows"]

        class _Run:
            lastHistoryStep = max(int(k) for k in rows) if rows else None

        return _Run()


def history(run_id):
    """Test helper: {step: row} of a run as written."""
    return {int(k): v for k, v in json.load(open(_path(run_id)))["rows"].items()}


def runs():
    return sorted(n[:-5] for n in os.listdir(_dir()) if n.endswith(".json"))
