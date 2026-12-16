"""Downstream tasks (src/core/downstream.py, src/core/lm_eval_model.py;
documents/notes/downstream_tasks.md).

Offline and on the CPU: tiny models, a toy tokenizer and toy lm-eval tasks on local
files. What needs the real benchmarks or a GPU is recorded in the notes.
"""

import datetime
import gzip
import json
import logging
import os
import shutil
import stat
import subprocess
from types import SimpleNamespace

import pytest
import torch
import yaml
from omegaconf import OmegaConf

import checkpoint_fixtures as fx
from src.core import downstream
from src.core import export as ex
from src.core.ame import AMEAttention
from src.core.lm_eval_model import ScoringLM, export_lm

REPO_ROOT = fx.REPO_ROOT
needs_data = pytest.mark.skipif(
    not all(os.path.isdir(os.path.join(REPO_ROOT, d)) for d in ("data", "data_eval")),
    reason="local dummy dataset not present",
)
VOCAB = 320  # the toy tokenizer's: 256 bytes, the end-of-text token and some merges
TEXT = (
    "the cat sat on the mat while the other cats were sitting on the other mat. "
    "a dog did not see that the cat was there, and the cats did not see the dog. "
    "why did the dog sit there? because the mat was the only thing that it liked. "
)


@pytest.fixture(autouse=True)
def own_process():
    """The evaluator's command sets log levels and variables for a process of its own.
    Here that is the test session's, so they are put back for the tests that follow."""
    root = logging.getLogger()
    loggers = [root, *map(logging.getLogger, ("src", downstream.__name__, "lm_eval"))]
    levels, handlers = [log.level for log in loggers], list(root.handlers)
    variables = dict(os.environ)
    yield
    for log, level in zip(loggers, levels):
        log.setLevel(level)
    root.handlers[:] = handlers
    os.environ.clear()
    os.environ.update(variables)


@pytest.fixture(scope="module")
def tokenizer():
    """A byte-level BPE like GPT-NeoX's, where a word carries its leading space."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    toy = Tokenizer(models.BPE())
    toy.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    toy.decoder = decoders.ByteLevel()
    toy.train_from_iterator(
        [TEXT],
        trainers.BpeTrainer(
            vocab_size=VOCAB,
            special_tokens=["<|endoftext|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    return PreTrainedTokenizerFast(tokenizer_object=toy, eos_token="<|endoftext|>")


# ---- the arithmetic ----------------------------------------------------------------


def one_by_one(model, context, continuation, max_length):
    """The same two answers, from one full forward pass without padding."""
    tokens = (context + continuation)[-(max_length + 1) :]
    ids = torch.tensor([tokens])
    with torch.no_grad():
        logits = model(ids[:, :-1])[0].double()
    logits = logits[-len(continuation) :]
    target = ids[0, -len(continuation) :]
    total = logits.log_softmax(-1).gather(-1, target[:, None]).sum().item()
    return total, bool((logits.argmax(-1) == target).all())


@pytest.mark.parametrize("attention", ["ame", "gqa", "gdn2"])
def test_scores_do_not_depend_on_the_batch(attention):
    model = fx.build(fx.h4_config(attention), seed=3).eval()
    max_length = fx.SEQ - 1
    generator = torch.Generator().manual_seed(0)
    sizes = [(1, 1), (3, 2), (1, 7), (9, 1), (6, 6), (14, 1), (30, 4), (12, 9), (2, 15)]
    requests = []
    for context_len, continuation_len in sizes * 3:
        ids = torch.randint(
            0, fx.VOCAB, (context_len + continuation_len,), generator=generator
        ).tolist()
        requests.append((None, ids[:context_len], ids[context_len:]))
    # One continuation that greedy decoding gives.
    best = model(torch.tensor([requests[0][1]]))[0, -1].argmax().item()
    requests.append((None, requests[0][1], [best]))

    lm = ScoringLM(
        body=lambda ids: model.encoder(model.embedding(ids), ids),
        head=model.head,
        tokenizer=SimpleNamespace(eos_token_id=0),
        max_length=max_length,
        device="cpu",
        batch_tokens=64,
    )
    answers = lm._loglikelihood_tokens(requests)
    for (_, context, continuation), (logprob, greedy) in zip(requests, answers):
        expected, expected_greedy = one_by_one(model, context, continuation, max_length)
        assert logprob == pytest.approx(expected, abs=2e-4)
        assert greedy == expected_greedy
    assert answers[-1][1] is True
    assert lm.truncated == 3 * sum(a + b > max_length + 1 for a, b in sizes)


def test_a_request_that_cannot_be_scored_is_refused():
    lm = ScoringLM(None, None, SimpleNamespace(eos_token_id=0), 4, "cpu")
    with pytest.raises(ValueError, match="does not fit"):
        lm._loglikelihood_tokens([(None, [1], [2] * 5)])
    with pytest.raises(ValueError, match="needs a context"):
        lm._loglikelihood_tokens([(None, [1], [])])


def test_it_scores_as_lm_evals_own_wrapper_does(tokenizer):
    """One random GPT-NeoX, read by lm-eval's HFLM and by ScoringLM."""
    from lm_eval.api.instance import Instance
    from lm_eval.models.huggingface import HFLM
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(0)
    model = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            vocab_size=VOCAB,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            max_position_embeddings=64,
            use_cache=False,
        )
    ).eval()
    pairs = [
        ("", " the cat sat on the mat."),  # BLiMP's form
        ("the cat", " sat on the mat"),
        ("the cat ", "sat on the mat"),  # the space moves to the continuation
        ("why did the dog sit there?", " because"),
        (TEXT, " the dog"),  # longer than the model reads
        ("a dog", TEXT[:40]),
        ("the", " other"),
        ("the", " mat"),
    ]
    requests = [
        Instance(
            request_type="loglikelihood",
            doc={},
            arguments=pair,
            idx=i,
            metadata=("toy", i, 1),
        )
        for i, pair in enumerate(pairs)
    ]
    reference = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=3,
        max_length=32,
        device="cpu",
        dtype="float32",
    )
    lm = ScoringLM(
        body=lambda ids: model.gpt_neox(ids).last_hidden_state,
        head=model.embed_out,
        tokenizer=tokenizer,
        max_length=32,
        device="cpu",
        batch_tokens=70,
    )
    theirs = reference.loglikelihood(requests, disable_tqdm=True)
    ours = lm.loglikelihood(requests, disable_tqdm=True)
    for pair, (a, a_greedy), (b, b_greedy) in zip(pairs, theirs, ours):
        assert b == pytest.approx(a, abs=1e-4), pair
        assert b_greedy == a_greedy, pair
    assert lm.truncated == 1


# ---- the suites --------------------------------------------------------------------


def lm_eval_tasks(*folders):
    """lm-eval's own task files, read from a few of its folders: all of them take it a
    minute to index on a cold disk."""
    import lm_eval
    from lm_eval.tasks import TaskManager

    root = os.path.join(os.path.dirname(lm_eval.__file__), "tasks")
    return TaskManager(
        include_path=[os.path.join(root, folder) for folder in folders],
        include_defaults=False,
    )


def test_the_suites_are_lm_eval_tasks_with_the_logged_metric():
    manager = lm_eval_tasks(
        "hellaswag",
        "arc",
        "piqa",
        "sciq",
        "lambada",
        "openbookqa",
        "siqa",
        "winogrande",
        "blimp",
    )
    used = {downstream.split_name(name)[0] for name in downstream.FULL}
    assert used == set(downstream.HEADLINE)
    assert set(downstream.FAST) <= set(downstream.FULL)
    assert len(set(downstream.FULL)) == len(downstream.FULL)  # nothing scored twice
    for task, metric in downstream.HEADLINE.items():
        config = manager._get_config(task)
        listed = config.get("metric_list") or config.get("aggregate_metric_list")
        if listed is None:  # the multiple-choice default: acc and acc_norm
            assert config["output_type"] == "multiple_choice", task
        else:
            assert metric in [entry["metric"] for entry in listed], task


@pytest.mark.parametrize(
    "spec, message",
    [
        ("quick", "not a suite"),
        ("hellaswag/0", "as a list"),
        (["hellaswag"], "<task>/<n-shot>"),
        (["hellaswag/0-shot"], "<task>/<n-shot>"),
        (["mmlu/0"], "no logged number"),
        (["piqa/0", "piqa/0"], "twice"),
    ],
)
def test_a_task_list_that_means_nothing_is_refused(spec, message):
    with pytest.raises(ValueError, match=message):
        downstream.resolve_tasks(spec)


def test_a_task_list_is_a_suite_or_names():
    assert downstream.resolve_tasks(None) == []
    assert downstream.resolve_tasks("fast") == list(downstream.FAST)
    names = OmegaConf.create(["piqa/5", "hellaswag/0"])
    assert downstream.resolve_tasks(names) == ["piqa/5", "hellaswag/0"]


# ---- one model, toy tasks ----------------------------------------------------------

QUESTIONS = [
    {"context": "the cat sat on the", "choices": [" mat", " dog", " other"], "gold": 0},
    {"context": "a dog did not", "choices": [" see", " sitting"], "gold": 0},
    {
        "context": "why did the dog",
        "choices": [" mat there?", " sit there?"],
        "gold": 1,
    },
    {"context": "the cats were", "choices": [" sitting on the mat", " a"], "gold": 0},
]


@pytest.fixture
def toy_tasks(tmp_path, monkeypatch, tokenizer):
    """Two lm-eval tasks on a local file, known to the evaluator as `toy` and `other`,
    and the toy tokenizer under whatever name an export has."""
    folder = tmp_path / "tasks"
    folder.mkdir()
    data = folder / "questions.jsonl"
    data.write_text("".join(json.dumps(question) + "\n" for question in QUESTIONS))
    for task in ("toy", "other"):
        (folder / f"{task}.yaml").write_text(
            yaml.safe_dump(
                {
                    "task": task,
                    "dataset_path": "json",
                    "dataset_kwargs": {"data_files": {"test": str(data)}},
                    "test_split": "test",
                    "fewshot_split": "test",
                    "output_type": "multiple_choice",
                    "doc_to_text": "{{context}}",
                    "doc_to_choice": "{{choices}}",
                    "doc_to_target": "gold",
                    "target_delimiter": "",
                }
            )
        )
    import lm_eval.tasks
    import transformers

    manager = lm_eval.tasks.TaskManager(
        include_path=str(folder), include_defaults=False
    )
    monkeypatch.setattr(lm_eval.tasks, "TaskManager", lambda: manager)
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda name: tokenizer
    )
    monkeypatch.setitem(downstream.HEADLINE, "toy", "acc")
    monkeypatch.setitem(downstream.HEADLINE, "other", "acc_norm")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    return ["toy/0", "other/1"]


def trained_model(root, attention="ame", ids=None):
    """A tiny trained model's checkpoint and export, where a Slurm job leaves them in
    its experiment's folder `root`."""
    os.makedirs(root, exist_ok=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fx, "VOCAB", VOCAB)
        patch.setenv("SLURM_JOB_ID", "12")
        patch.setenv("SLURM_ARRAY_TASK_ID", "0")
        patch.chdir(root)
        made = fx.write_single_process(
            "", attention, mem_parallel=attention == "ame", legacy=False
        )
    made["folder"] = os.path.join(str(root), made["folder"])
    config = made["config"]
    config["trainer"]["train_dataloader"] = {
        "dataset": {"tokenize_fn": {"_target_": "src.core.datasets.neox_tokenize_fn"}}
    }
    made["export"] = ex.convert_checkpoint(
        made["folder"], config, wandb=ids, final_ce=3.25, cuda=False
    )
    return made


@pytest.fixture(scope="module")
def ame_model(tmp_path_factory):
    ids = {"entity": "us", "project": "nano", "run_id": "abc"}
    return trained_model(tmp_path_factory.mktemp("ame"), ids=ids)


@pytest.fixture
def export(ame_model):
    """The export without scores, whatever an earlier test left."""
    shutil.rmtree(os.path.join(ame_model["export"], "downstream"), ignore_errors=True)
    return ame_model["export"]


def test_the_export_is_scored_as_the_trained_model(ame_model, export, toy_tasks):
    """The numbers and files of a whole evaluation, against the checkpoint's model
    scored by hand."""
    values, errors = downstream.evaluate_export(export, toy_tasks, "cpu", log=False)
    assert errors == {} and set(values) == set(toy_tasks)

    model = ex.load_export(export).model
    loaded = ex.load_export(export, numerics="fp32")
    lm = export_lm(loaded, "cpu")
    kernels = [m.backend for m in loaded.model.modules() if isinstance(m, AMEAttention)]
    assert kernels and set(kernels) == {"reference"}
    chosen = []
    for question in QUESTIONS:
        context = lm.tok_encode(question["context"])
        scores = [
            one_by_one(model, context, lm.tok_encode(choice), lm.max_length)[0]
            for choice in question["choices"]
        ]
        chosen.append(scores.index(max(scores)) == question["gold"])
    assert values["toy/0"] == sum(chosen) / len(chosen)

    record = json.load(open(downstream.record_path(export, "other/1")))
    assert record["task"] == "other" and record["num_fewshot"] == 1
    assert record["metric"] == "acc_norm" and record["value"] == values["other/1"]
    assert record["model"]["wandb"]["run_id"] == "abc"
    assert record["model"]["final_ce"] == 3.25 and record["numerics"] == "tf32"
    assert record["lm_eval"]["results"]["other"]["acc_norm,none"] == record["value"]
    assert "samples" not in record["lm_eval"]
    assert sorted(os.listdir(os.path.join(export, "downstream"))) == [
        "other_1shot.json",
        "other_1shot_samples.jsonl.gz",
        "toy_0shot.json",
        "toy_0shot_samples.jsonl.gz",
    ]

    with gzip.open(downstream.samples_path(export, "toy/0"), "rt") as f:
        lines = [json.loads(line) for line in f]
    assert [line["doc_id"] for line in lines] == [0, 1, 2, 3]
    assert [len(line["logprobs"]) for line in lines] == [3, 2, 2, 2]
    assert [line["acc"] for line in lines] == [float(right) for right in chosen]
    for line, question in zip(lines, QUESTIONS):
        best = line["logprobs"].index(max(line["logprobs"]))
        assert (best == question["gold"]) == bool(line["acc"])


def test_each_task_logs_its_own_metric(toy_tasks):
    """An LM that finds short answers likelier, and long ones per byte: the two
    accuracies then differ."""
    import lm_eval.tasks
    from lm_eval.api.model import LM

    class Short(LM):
        loglikelihood_rolling = generate_until = None

        def loglikelihood(self, requests, disable_tqdm=False):
            assert torch.backends.cuda.matmul.allow_tf32  # NUMERICS
            return [(-10.0 - len(request.args[1]), False) for request in requests]

    manager = lm_eval.tasks.TaskManager()
    before = torch.backends.cuda.matmul.allow_tf32
    assert downstream.score(Short(), "toy/0", manager)[0] == 0.5  # acc
    assert downstream.score(Short(), "other/0", manager)[0] == 0.25  # acc_norm
    assert torch.backends.cuda.matmul.allow_tf32 == before


def test_data_on_disk_is_read_without_asking_the_hub(toy_tasks, monkeypatch):
    """The hub refuses a cluster that asks too often, and BLiMP alone asks 879 times."""
    import datasets
    import lm_eval.tasks
    from lm_eval.api.model import LM

    class AnyLM(LM):
        loglikelihood_rolling = generate_until = None

        def loglikelihood(self, requests):
            return [(-1.0, False) for _ in requests]

    load, asked, on_disk = datasets.load_dataset, [], True

    def load_dataset(*args, **kwargs):
        offline = datasets.config.HF_HUB_OFFLINE
        asked.append("disk" if offline else "hub")
        if offline and not on_disk:
            raise ConnectionError("offline mode is enabled")
        return load(*args, **kwargs)

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    monkeypatch.setattr(datasets.config, "HF_HUB_OFFLINE", False)
    verbosity = datasets.logging.get_verbosity()
    manager = lm_eval.tasks.TaskManager()

    downstream.score(AnyLM(), "toy/0", manager)
    assert asked == ["disk"]
    on_disk = False
    downstream.score(AnyLM(), "toy/0", manager)
    assert asked == ["disk", "disk", "hub"]

    # What the hub itself answers is not hidden, and nothing stays switched.
    load = None
    with pytest.raises(TypeError):
        downstream.score(AnyLM(), "toy/0", manager)
    assert datasets.load_dataset is load_dataset
    assert datasets.config.HF_HUB_OFFLINE is False
    assert datasets.logging.get_verbosity() == verbosity


def test_a_scored_task_is_not_scored_again(export, toy_tasks, monkeypatch):
    values, _ = downstream.evaluate_export(export, toy_tasks, "cpu", log=False)
    scored = []
    score = downstream.score
    monkeypatch.setattr(
        downstream,
        "score",
        lambda lm, name, *rest: scored.append(name) or score(lm, name, *rest),
    )
    assert downstream.evaluate_export(export, toy_tasks, "cpu", log=False) == (
        values,
        {},
    )
    assert scored == []
    # A file cut short, or one of an older evaluator, does not count as a result.
    with open(downstream.record_path(export, "toy/0"), "w") as f:
        f.write('{"format": "nano-down')
    downstream.evaluate_export(export, toy_tasks, "cpu", log=False)
    assert scored == ["toy/0"]
    monkeypatch.setattr(downstream, "EVALUATOR_VERSION", 99)
    downstream.evaluate_export(export, toy_tasks, "cpu", log=False)
    assert scored == ["toy/0", "toy/0", "other/1"]
    downstream.evaluate_export(export, ["toy/0"], "cpu", overwrite=True, log=False)
    assert scored[3:] == ["toy/0"]


def test_a_task_that_fails_leaves_the_others_and_is_tried_twice(
    export, toy_tasks, monkeypatch
):
    score, tries = downstream.score, []

    def failing(lm, name, *rest):
        tries.append(name)
        if name == "toy/0":
            raise ConnectionError("no hub")
        return score(lm, name, *rest)

    monkeypatch.setattr(downstream, "score", failing)
    logged = {}
    monkeypatch.setattr(
        downstream, "log_to_wandb", lambda ids, values: logged.update(values)
    )
    values, errors = downstream.evaluate_export(export, toy_tasks, "cpu")
    assert tries == ["toy/0", "other/1", "toy/0"]
    assert set(values) == {"other/1"} and errors == {"toy/0": "ConnectionError: no hub"}
    assert logged == values
    assert not os.path.exists(downstream.record_path(export, "toy/0"))


def test_a_write_that_fails_leaves_the_old_file_and_no_other(tmp_path):
    path = str(tmp_path / "downstream" / "toy_0shot.json")
    with downstream._replacing(path) as temporary:
        with open(temporary, "w") as f:
            f.write("old")
    with pytest.raises(OSError, match="no space"):
        with downstream._replacing(path) as temporary:
            with open(temporary, "w") as f:
                f.write("ne")
            raise OSError("no space")
    assert os.listdir(os.path.dirname(path)) == ["toy_0shot.json"]
    assert open(path).read() == "old"


def test_a_quick_look_leaves_nothing(export, toy_tasks, monkeypatch):
    monkeypatch.setattr(downstream, "log_to_wandb", pytest.fail)
    values, errors = downstream.evaluate_export(export, toy_tasks, "cpu", limit=2)
    assert set(values) == set(toy_tasks) and not errors
    assert not os.path.exists(os.path.join(export, "downstream"))


def test_a_task_that_fixes_its_own_n_shot_is_not_logged_under_another(
    export, toy_tasks, tmp_path
):
    """lm-eval keeps a task file's `num_fewshot: 0` whatever it is asked for."""
    import lm_eval.tasks

    path = tmp_path / "tasks" / "toy.yaml"
    config = yaml.safe_load(path.read_text())
    path.write_text(yaml.safe_dump({**config, "num_fewshot": 0}))
    lm = export_lm(ex.load_export(export), "cpu")
    manager = lm_eval.tasks.TaskManager()
    with pytest.raises(ValueError, match="at \\[0\\] shots, not 5"):
        downstream.score(lm, "toy/5", manager)


# ---- W&B ---------------------------------------------------------------------------


class Summary(dict):
    def __init__(self, run, values):
        super().__init__(values)
        self._run = run

    def update(self, values):
        super().update(values)
        self._run.store(dict(self))


class FakeApi:
    """wandb.Api() on one run. `states`: what asking for it gives in turn, as (state,
    seconds since its last heartbeat). A write shows up `lag` reads later."""

    def __init__(self, summary, states=(("finished", 3600),), store=None, lag=0):
        self.stored, self.states, self.paths = dict(summary), list(states), []
        self._store = store or (lambda values: values)
        self.lag, self.stale = lag, []

    def __call__(self):
        return self

    def store(self, values):
        self.stale = [self.stored] * self.lag
        self.stored = self._store(values)

    def run(self, path):
        self.paths.append(path)
        state, age = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        beat = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
            seconds=age
        )
        run = SimpleNamespace(
            state=state,
            heartbeat_at=beat.strftime("%Y-%m-%dT%H:%M:%SZ"),
            store=self.store,
        )
        run.summary = Summary(run, self.stale.pop() if self.stale else self.stored)
        return run


IDS = {"entity": "us", "project": "nano", "run_id": "abc"}


def test_the_scores_join_the_summary_of_the_finished_run(monkeypatch):
    import wandb

    states = [("running", 5), ("running", 3600), ("finished", 20), ("finished", 200)]
    api = FakeApi({"steps/final_ce": 3.1}, states)
    monkeypatch.setattr(wandb, "Api", api)
    waits = []
    monkeypatch.setattr(downstream.time, "sleep", waits.append)
    downstream.log_to_wandb(IDS, {"hellaswag/0": 0.31})
    # The run's own summary comes first: W&B finishes it after the run's end.
    assert len(waits) == 3
    assert set(api.paths) == {"us/nano/abc"}
    assert api.stored == {"steps/final_ce": 3.1, "hellaswag/0": 0.31}


def test_a_write_that_shows_up_late_is_waited_for(monkeypatch):
    import wandb

    monkeypatch.setattr(wandb, "Api", FakeApi({"steps/final_ce": 3.1}, lag=2))
    waits = []
    monkeypatch.setattr(downstream.time, "sleep", waits.append)
    downstream.log_to_wandb(IDS, {"hellaswag/0": 0.31})
    assert len(waits) == 2


def test_a_run_still_training_is_not_written_to(monkeypatch):
    import wandb

    api = FakeApi({"steps/final_ce": 3.1}, states=[("running", 5)])
    monkeypatch.setattr(wandb, "Api", api)
    monkeypatch.setattr(downstream.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="still running"):
        downstream.log_to_wandb(IDS, {"hellaswag/0": 0.31}, patience=-1)
    assert api.stored == {"steps/final_ce": 3.1}


@pytest.mark.parametrize(
    "store, message",
    [
        (lambda values: {"hellaswag/0": values["hellaswag/0"]}, "lost .*final_ce"),
        (lambda values: {"steps/final_ce": 3.1}, "not set .*hellaswag/0"),
    ],
)
def test_a_summary_that_did_not_keep_its_values_is_reported(
    monkeypatch, store, message
):
    import wandb

    monkeypatch.setattr(wandb, "Api", FakeApi({"steps/final_ce": 3.1}, store=store))
    clock = iter(range(0, 10_000, 50))
    monkeypatch.setattr(downstream.time, "time", lambda: 2e9 + next(clock))
    monkeypatch.setattr(downstream.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match=message):
        downstream.log_to_wandb(IDS, {"hellaswag/0": 0.31})


def test_a_model_without_a_run_is_scored_to_files_only(monkeypatch):
    import wandb

    monkeypatch.setattr(wandb, "Api", pytest.fail)
    downstream.log_to_wandb(None, {"hellaswag/0": 0.31})
    downstream.log_to_wandb({**IDS, "run_id": None}, {"hellaswag/0": 0.31})


# ---- finding a model ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text, path",
    [
        ("ideas_cv/nano-ame/b4jgmwco", "ideas_cv/nano-ame/b4jgmwco"),
        (
            "https://wandb.ai/ideas_cv/nano-ame/runs/b4jgmwco?nw=x",
            "ideas_cv/nano-ame/b4jgmwco",
        ),
        (
            "https://ideas.wandb.io/ideas_cv/nano-ame/runs/b4jgmwco/overview",
            "ideas_cv/nano-ame/b4jgmwco",
        ),
        ("b4jgmwco", None),
        ("checkpoint/step_10", None),
        ("/lustre/nano/checkpoint/step_10", None),
        ("https://wandb.ai/ideas_cv/nano-ame", None),
    ],
)
def test_a_run_is_named_by_its_path_or_its_url(text, path):
    assert downstream._wandb_path(text) == path


def test_a_model_is_found_by_its_folder(tmp_path):
    made = trained_model(tmp_path, "gqa")
    assert downstream.find_export(made["export"]) == made["export"]
    # A checkpoint carries its own config; its export is made once.
    shutil.rmtree(made["export"])
    first = downstream.find_export(made["folder"])
    assert ex.read_meta(first)["step"] == fx.STEPS - 1
    before = os.path.getmtime(os.path.join(first, ex.META_FILE))
    assert downstream.find_export(made["folder"]) == first
    assert os.path.getmtime(os.path.join(first, ex.META_FILE)) == before

    with pytest.raises(ValueError, match="neither an export nor a checkpoint"):
        downstream.find_export(str(tmp_path))
    with pytest.raises(ValueError, match="not a W&B run"):
        downstream.find_export(str(tmp_path / "nowhere"))


@pytest.mark.parametrize("absolute", [False, True])
def test_a_model_is_found_by_its_run(tmp_path, monkeypatch, absolute):
    """From the run's own record of where its jobs worked. The run was requeued once:
    its last job holds the final checkpoint. A run that saved under an absolute path,
    as on entropy, has nothing in its working folder."""
    work = tmp_path / "experiment"
    made = trained_model(work, "gqa")
    shutil.rmtree(made["export"])
    config = made["config"]
    if absolute:
        config["trainer"]["checkpoint"]["save"]["path"] = str(work / "checkpoint")
    job = {
        "working_dir": str(tmp_path / "clone" if absolute else work),
        "slurm_array_task_id": "0",
    }
    config = {
        **config,
        "run_env": {**job, "slurm_job_id": "11"},
        "run_env_history": [
            {**job, "slurm_job_id": "11"},
            {**job, "slurm_job_id": "12"},
        ],
    }
    monkeypatch.setattr(ex, "from_wandb", lambda path: (config, 3.5, dict(IDS)))

    found = downstream.find_export("us/nano/abc")
    exports = work / "checkpoint" / "export" if absolute else work / "export"
    assert found == str(exports / "12" / "0" / f"step_{fx.STEPS - 1}")
    meta = ex.read_meta(found)
    assert meta["wandb"] == IDS and meta["final_ce"] == 3.5 and meta["final"]
    # The next time the export itself is found, with the checkpoint gone.
    shutil.rmtree(work / "checkpoint" / "12")
    assert downstream.find_export("us/nano/abc") == found
    shutil.rmtree(exports)
    with pytest.raises(FileNotFoundError, match="trained elsewhere"):
        downstream.find_export("us/nano/abc")
    config["trainer"]["checkpoint"]["save"]["path"] = None
    with pytest.raises(ValueError, match="saved no checkpoint"):
        downstream.find_export("us/nano/abc")


def test_after_training_the_jobs_own_final_export_is_scored(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "12")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    root = tmp_path / "export"
    config = {"trainer": {"checkpoint": {"save": {"export_path": str(root)}}}}
    with pytest.raises(FileNotFoundError, match="no final export"):
        downstream.trained_export(config)

    def put(job, task, step, final, age):
        folder = root / job / task / f"step_{step}"
        os.makedirs(folder)
        (folder / ex.META_FILE).write_text(
            json.dumps({"format": "nano-export", "version": 1, "final": final})
        )
        os.utime(folder, (1e9 - age, 1e9 - age))
        return str(folder)

    put("11", "1", 99, True, age=50)
    newest = put("12", "1", 99, True, age=10)
    put("12", "1", 50, False, age=5)
    put("12", "0", 99, True, age=1)  # another task of the array
    monkeypatch.setattr(ex, "read_meta", lambda f: json.load(open(f + "/meta.json")))
    assert downstream.trained_export(config) == newest


# ---- configs and the job script ----------------------------------------------------


def composed(folder, name, overrides=()):
    from hydra import compose, initialize_config_dir

    import resolver  # noqa: F401
    from grid_generator.generate_configs import create_grid_config

    with initialize_config_dir(
        version_base=None, config_dir=os.path.join(REPO_ROOT, "configs", folder)
    ):
        cfg = compose(config_name=name, overrides=list(overrides))
    return [point for point, _ in create_grid_config(cfg)]


def test_a_standard_run_is_scored_on_the_fast_suite():
    from src.definitions import check_point

    [point] = composed("standard", "ame_h16_4gpu")
    assert check_point(point).downstream.tasks == "fast"
    assert not downstream.is_job(point)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"tasks": "quick"}, "not a suite"),
        ({"task": "fast"}, "task"),
        ({"tasks": ["mmlu/0"]}, "no logged number"),
    ],
)
def test_a_training_config_with_a_wrong_downstream_block_is_refused(change, message):
    from src.definitions import check_point

    [point] = composed("standard", "dense_h12")
    point["downstream"] = change
    with pytest.raises(Exception, match=message):
        check_point(point)


def test_scoring_after_training_needs_the_export():
    from src.definitions import check_point

    [point] = composed("standard", "dense_h12")
    point["trainer"]["checkpoint"]["save"]["export_path"] = None
    with pytest.raises(Exception, match="export_path"):
        check_point(point)
    point["downstream"]["tasks"] = None
    check_point(point)


@pytest.mark.parametrize("name", ["evaluate", "evaluate_entropy"])
def test_an_evaluation_config_names_its_models(name):
    runs = "downstream.models=[us/nano/abc,us/nano/def]"
    [point] = composed("downstream", name, [runs])
    assert downstream.is_job(point)
    node = downstream.check_job(point)
    assert list(node.models) == ["us/nano/abc", "us/nano/def"] and node.tasks == "full"
    one = {"models": "/lustre/export/12/0/step_3", "tasks": ["piqa/5"]}
    assert list(downstream.check_job({"downstream": one}).tasks) == ["piqa/5"]

    for change, message in (
        ({"models": []}, "got None"),
        ({"models": [7]}, "got 7"),
        ({"models": ["checkpoint/step_3"]}, "got 'checkpoint/step_3'"),
        ({"tasks": None}, "nothing to evaluate"),
        ({"tasks": "quick"}, "not a suite"),
        ({"overwrit": True}, "overwrit"),
    ):
        with pytest.raises(Exception, match=message):
            downstream.check_job(
                {**point, "downstream": {**point["downstream"], **change}}
            )
    [training] = composed("standard", "dense_h12")
    training["downstream"]["models"] = ["us/nano/abc"]
    with pytest.raises(ValueError, match="both trains a model"):
        downstream.check_job(training)


def test_a_continuation_may_change_what_is_scored():
    from src.core.checkpointing import config_fingerprint

    [point] = composed("standard", "ame_h12")
    config = OmegaConf.to_container(OmegaConf.create(point), resolve=True)
    other = {**config, "downstream": {"tasks": "full"}}
    assert config_fingerprint(config) == config_fingerprint(other)


def exp_job(tmp_path, monkeypatch, **kwargs):
    from grid_generator.sbatch_builder import generate_sbatch_script

    monkeypatch.chdir(tmp_path)
    generate_sbatch_script(
        OmegaConf.create({"time": "0-01:00:00", "nodes": 1}),
        "generated_configs",
        1,
        None,
        None,
        **kwargs,
    )
    return tmp_path / "exp.job"


def run_job(job, training=0, scoring=0, requeued=False):
    """exp.job under bash, with stand-ins for Slurm: (exit status, what was called)."""
    folder = job.parent
    calls = folder / "calls"
    calls.write_text("")
    commands = {
        "srun": (
            f'echo "srun $@" >> {calls}\n'
            'case "$*" in\n'
            f"*src.core.downstream*) exit {scoring};;\n"
            f"*) {'touch REQUEUE_77;' if requeued else ''} exit {training};;\n"
            "esac\n"
        ),
        "scontrol": f'echo "scontrol $@" >> {calls}\necho node1\n',
    }
    (folder / "bin").mkdir(exist_ok=True)
    for name, body in commands.items():
        path = folder / "bin" / name
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    env = {
        "PATH": f"{folder / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "SLURM_JOB_ID": "77",
        "SLURM_JOBID": "77",
        "SLURM_ARRAY_TASK_ID": "0",
        "SLURM_NNODES": "1",
        "SLURM_GPUS_ON_NODE": "4",
        "SLURM_NODELIST": "node1",
    }
    done = subprocess.run(["bash", str(job)], cwd=folder, env=env, timeout=60)
    lines = [
        line for line in calls.read_text().splitlines() if "show hostname" not in line
    ]
    kinds = []
    for line in lines:
        if "src.core.downstream" in line:
            assert "--config=generated_configs/config_0.yaml" in line
            assert "--nodes=1 --ntasks=1" in line
            kinds.append("score")
        elif "main.py" in line:
            kinds.append("train")
        elif "requeue 77" in line:
            kinds.append("requeue")
        else:
            pytest.fail(line)
    return done.returncode, kinds


@pytest.mark.parametrize("requeue", [False, True])
def test_exp_job_scores_what_it_trained(tmp_path, monkeypatch, requeue):
    job = exp_job(tmp_path, monkeypatch, requeue=requeue, downstream="after")
    assert run_job(job) == (0, ["train", "score"])
    assert run_job(job, scoring=1) == (0, ["train", "score"])  # the run is done
    assert run_job(job, training=3) == (3, ["train"])


def test_exp_job_does_not_score_a_run_that_will_go_on(tmp_path, monkeypatch):
    job = exp_job(tmp_path, monkeypatch, requeue=True, downstream="after")
    assert run_job(job, requeued=True) == (0, ["train", "requeue"])


@pytest.mark.parametrize("requeue", [False, True])
def test_exp_job_without_downstream_tasks_only_trains(tmp_path, monkeypatch, requeue):
    job = exp_job(tmp_path, monkeypatch, requeue=requeue)
    assert run_job(job) == (0, ["train"])
    assert run_job(job, training=3) == (3, ["train"])


def test_an_evaluation_job_only_scores(tmp_path, monkeypatch):
    job = exp_job(tmp_path, monkeypatch, downstream="only")
    assert run_job(job) == (0, ["score"])
    assert run_job(job, scoring=1) == (1, ["score"])


# ---- the command -------------------------------------------------------------------


def test_the_command_scores_every_model_it_can(
    ame_model, export, toy_tasks, tmp_path, monkeypatch, capsys
):
    logged = []
    monkeypatch.setattr(
        downstream, "log_to_wandb", lambda ids, values: logged.append((ids, values))
    )
    config = {
        "downstream": {
            "models": [str(tmp_path / "nowhere"), export],
            "tasks": toy_tasks,
        }
    }
    path = tmp_path / "config_0.yaml"
    path.write_text(yaml.safe_dump(config))
    assert downstream.main(["--config", str(path)]) == 1  # one model is missing
    [(ids, values)] = logged
    assert ids["run_id"] == "abc" and set(values) == set(toy_tasks)
    printed = capsys.readouterr().out
    assert export in printed and "toy/0" in printed

    by_hand = ["--model", export, "--tasks", ",".join(toy_tasks), "--no-wandb"]
    assert downstream.main(by_hand) == 0
    assert len(logged) == 1


@needs_data
def test_a_run_is_scored_after_its_training(toy_tasks, tmp_path, monkeypatch, capsys):
    """exp.job's two steps in a row: main.py trains and leaves its export, then the
    evaluator finds it from the same config."""
    from run_helpers import main_py, scratch_dir

    cwd = scratch_dir(tmp_path)
    main_py(
        [
            "common.attention.type=ame",
            "+trainer.mem_parallel_size=1",
            "trainer.n_steps=3",
            "trainer.checkpoint.save.path=checkpoint",
            "trainer.checkpoint.save.export_path=export",
        ],
        cwd=cwd,
    )
    path = tmp_path / "config_0.yaml"
    save = {"path": "checkpoint", "export_path": "export"}
    path.write_text(
        yaml.safe_dump(
            {
                "trainer": {"checkpoint": {"save": save}},
                "downstream": {"tasks": toy_tasks},
            }
        )
    )
    monkeypatch.chdir(cwd)
    for name in ("SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID"):
        monkeypatch.delenv(name, raising=False)
    assert downstream.main(["--config", str(path)]) == 0
    export = os.path.join(cwd, "export", "step_2")
    assert export in capsys.readouterr().out
    for name in toy_tasks:
        record = json.load(open(downstream.record_path(export, name)))
        assert record["model"]["step"] == 2 and record["model"]["final"] is True
        assert 0 <= record["value"] <= 1


def test_the_scorer_compiles_in_a_folder_of_its_job(tmp_path, monkeypatch):
    """A GDN-2 model compiles its kernel here too. Triton's own default is under $HOME,
    where jobs that score at the same time would break each other's files."""
    for name, value in (("TMPDIR", str(tmp_path)), ("SLURM_JOB_ID", "7")):
        monkeypatch.setenv(name, value)
    for name in ("TRITON_CACHE_DIR", "RANK"):
        monkeypatch.delenv(name, raising=False)
    config = tmp_path / "config_0.yaml"
    config.write_text("{}")  # no tasks: the command returns at once
    assert downstream.main(["--config", str(config)]) == 0
    assert os.environ["TRITON_CACHE_DIR"] == str(tmp_path / "triton-cache-7-rank0")


def test_a_training_config_without_tasks_scores_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(downstream, "evaluate_export", pytest.fail)
    path = tmp_path / "config_0.yaml"
    path.write_text(yaml.safe_dump({"downstream": {"tasks": None}}))
    assert downstream.main(["--config", str(path)]) == 0
    path.write_text(yaml.safe_dump({"trainer": {}}))
    assert downstream.main(["--config", str(path)]) == 0
