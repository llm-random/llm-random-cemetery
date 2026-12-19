"""Every full training of the H-balanced dense and AME models, one table per experiment.

Writes two files in documents/notes/ from W&B (entity ideas_cv, projects nano-ame and
nano-ame-parity): full_training_runs.md, the runs scored on the current held-out set (PR #200,
on ame_main since 2026-11-27), and full_training_runs_old.md, the runs before it, scored on the
old held-out set. Their final_ce values do not compare. A full training is a run configured for
its size's whole token budget, at batch 512 x 2,048 tokens: h12 3,815 steps (4B tokens), h16
7,630 (8B), h20 15,259 (16B). Two runs of 2026-11-07 have 3,812 and 7,625, the step formula of
the time. That rule alone leaves out smoke tests, benchmarks and every shorter run.

Every such run must sit in exactly one entry of SECTIONS, and every section in one file. The
script stops on a full-length run that no entry lists, on a listed id that W&B does not have and
on a section that mixes the two held-out sets, so a new run gets classified, never dropped: add
its id to its experiment (or to a new section), with a note if it needs one.

    ./.pixi/envs/default/bin/python documents/scripts/full_training_runs.py
    ./.pixi/envs/default/bin/python documents/scripts/full_training_runs.py --cache runs.jsonl

--cache reads the W&B pull from a JSON-lines file, or writes it there when the file is missing.
"""

import argparse
import datetime
import json
import math
import os
import sys
from zoneinfo import ZoneInfo

ENTITY = "ideas_cv"
PROJECTS = ("nano-ame", "nano-ame-parity")
FULL_STEPS = {3812, 3815, 7625, 7630, 15259}
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NOTES_DIR = os.path.join(REPO, "documents", "notes")
FILES = {False: "full_training_runs.md", True: "full_training_runs_old.md"}
CET = ZoneInfo("Europe/Warsaw")
V2_INIT = datetime.datetime(2026, 11, 25, tzinfo=CET)
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
KEEP_SUMMARY = ("_step", "_runtime", "steps/final_ce", "hellaswag/0")


# ---------------------------------------------------------------- W&B


def _flat(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _flat(v, prefix + k + ".")
        else:
            yield prefix + k, v


def pull():
    import wandb

    api = wandb.Api(timeout=180)
    for project in PROJECTS:
        for r in api.runs(f"{ENTITY}/{project}", per_page=100):
            config = {
                k: v
                for k, v in _flat(r.config)
                if not k.startswith(("model.", "cluster_switch."))
            }
            summary = {
                k: v for k, v in r.summary._json_dict.items() if k in KEEP_SUMMARY
            }
            yield dict(
                project=project,
                id=r.id,
                name=r.name,
                state=r.state,
                created=r.created_at,
                config=config,
                summary=summary,
            )


def load(cache):
    if cache and os.path.exists(cache):
        with open(cache) as f:
            return [json.loads(line) for line in f]
    runs = list(pull())
    if cache:
        with open(cache, "w") as f:
            for r in runs:
                f.write(json.dumps(r, default=str) + "\n")
    return runs


# ---------------------------------------------------------------- run fields


def cfg(r, key, default=None):
    return r["config"].get(key, default)


def is_ame(r):
    return cfg(r, "common.attention.type") == "ame"


def steps(r):
    return cfg(r, "trainer.n_steps")


def created(r):
    t = datetime.datetime.fromisoformat(str(r["created"]).replace("Z", "+00:00"))
    return t.astimezone(CET)


def completed(r):
    step = r["summary"].get("_step")
    return (
        step is not None
        and step >= steps(r) - 1
        and r["summary"].get("steps/final_ce") is not None
    )


def era(r):
    if cfg(r, "trainer.eval_dataloader.dataset.shuffle") is False:
        return "C"
    return "B" if created(r) >= V2_INIT else "A"


def pow2(n):
    return "2" + f"-{n}".translate(SUP)


def lr(r):
    n = int(cfg(r, "trainer.learning_rate"))
    if is_ame(r) and cfg(r, "trainer.bank_lr_ratio") == 4:
        return f"{pow2(n)} (banks {pow2(n - 2)})"
    return pow2(n)


def where(r):
    server = {"lem": "LEM", "entropy": "entropy", "helios": "Helios"}
    gpus = cfg(r, "world_size") or 1
    return f"{server[cfg(r, 'infrastructure.server')]}, {gpus} GPU{'s' if gpus > 1 else ''}"


def sigma(r):
    s = cfg(r, "common.attention.ame.bank_init_std")
    if s is None:
        return None
    e = math.floor(math.log10(s) + 1e-9)
    if e >= -2:
        return f"{float(f'{s:.3g}'):g}"
    return f"{round(s / 10**e, 2):g}e{e}"


def off(v):
    return v in (None, "none", False)


def gate_arm(r):
    """The gate arm's name as ame_attention_gate.md writes it, or None."""
    pre = "common.attention.ame." if is_ame(r) else "common.attention.gqa."
    read, out = cfg(r, pre + "read_gate"), cfg(r, pre + "output_gate")
    if off(read) and off(out):
        return None
    name = "" if off(read) else {"headwise": "Ahead", "elementwise": "Aelem"}[read]
    name += "" if off(out) else "B"
    act = {"sigmoid": "sig", "silu": "silu"}[cfg(r, pre + "gate_activation")]
    return f"`{name}_{act}`"


# ---------------------------------------------------------------- variants


STAGE_ARMS = {
    "s1_d": "S1-D: dense, RoPE",
    "s1_a0": "S1-A0: AME, no position signal (ALiBi slopes 0), no KV shift",
    "s2_n": "S2-N: S1-A0 at seed 124",
    "s2_p": "S2-P: AME + ALiBi",
    "s2_s": "S2-S: AME + KV shift, no ALiBi",
    "s2_ps": "S2-PS: AME + ALiBi + KV shift",
    "s2_d0": "S2-D0: dense without RoPE (NoPE)",
    "s1b_d": "S1b-D: dense, RoPE",
    "s1b_a0": "S1b-A0: AME, no position signal, no KV shift",
    "s2b_p": "S2b-P: AME + ALiBi",
    "s2b_s": "S2b-S: AME + KV shift, no ALiBi",
    "s2b_ps": "S2b-PS: AME + ALiBi + KV shift",
    "s1c_d": "S1c-D: dense, RoPE",
    "s2c_ps": "S2c-PS: AME + ALiBi + KV shift",
}


def stage_arm(r):
    return STAGE_ARMS[r["name"].split("_h")[0]]


PARITY = {
    "zavr33un": "P-REF: P1 with the reference attention, micro-batch 8 × 64",
    "u1zpx7lt": "AME-B1: production",
    "s65ebe41": "AME-B2: production",
    "w4hmw00o": "AME-B3: production",
    "jyvd2cza": "P1-1, first try",
    "c7vyd1n7": "P1-1: production without the bf16 compute copy",
    "1flt0emv": "P1-2: production without the bf16 compute copy",
    "t6cqf6fy": "P1-3: production without the bf16 compute copy",
    "csqalshd": "P1-16_1: P1 at micro-batch 16",
    "lj95a1s3": "P1-16_2: P1 at micro-batch 16",
    "3hdjxbzb": "P1-16_3: P1 at micro-batch 16",
    "6nxdqwme": "P0b: production at micro-batch 16 × 32",
    "zl5jv2n3": "AME-F1, first try",
    "gcfv6q7a": "AME-F1: P1 + fp32 attention (tf32x3), micro-batch 16",
    "w34pnud9": "AME-F2: P1 + fp32 attention (tf32x3), micro-batch 16",
    "hvq14082": "AME-F3: P1 + fp32 attention (tf32x3), micro-batch 16",
    "r86x2cjb": "D-B1: dense production",
    "0w2whzba": "D-B2: dense production",
    "1uld8i4r": "D-B3: dense production",
    "vzfga5w2": "D-F1: dense, fp32 attention",
    "dmgz7t9j": "D-F2, first try",
    "d1m3dhvk": "D-F2: dense, fp32 attention",
    "ke0qz3b7": "D-F3, first try",
    "nykk0dd9": "D-F3: dense, fp32 attention",
}

BANK_GATE = {
    "confidence": "B1 confidence gate",
    "context": "B2 context gate",
    "backoff": "B3 backoff gate",
    "stem": "ST stem gate",
    "none": "no gate",
    None: "no gate",
}


def bank_gate(r):
    text = (
        f"{BANK_GATE[cfg(r, 'common.attention.ame.bank_gate')]}, σ = {sigma(r) or '1'}"
    )
    trust = cfg(r, "common.attention.ame.confidence_init")
    if trust is not None:
        text += f", trust starts at {trust}"
    return text


INIT = {
    "355fr6rn": "dense (S1-D), new init bundle",
    "3vpbp9oj": "dense (S1b-D), new init bundle",
    "ycwqa7k9": "AME (S2-PS), new init bundle",
    "3lgj6lxg": "AME (S2b-PS), new init bundle",
    "l0vosr68": "dense, the bundle with the old embedding",
    "wbq7g4i8": "AME, the bundle with the old embedding",
    "ht7uhbe1": "AME, the bundle with the old embedding",
    "sho4z0q5": "AME, the bundle with the old embedding",
    "s7r0rfv4": "AME, the bundle with the old embedding",
    "4oj9ysgv": "dense, old init, embedding without weight decay",
    "4d5yuylb": "AME, old init, embedding without weight decay",
    "6k0wn5s6": "dense, old init + pkmf-scale `Linear`s and head",
    "x7tg7dpf": "AME (σ = 0.01, no gate), old init + pkmf-scale `Linear`s and head",
}

DOC_MASK = {
    "28sjg3ii": "dense (S1-D) + document mask, first try",
    "ts67c0g3": "AME (S2-PS) + document mask, first try",
    "k3xx6w71": "dense (S1-D) + document mask",
    "j6wxx6h2": "AME (S2-PS) + document mask",
}

SETTLE = {
    "zdmv3qci": "1: AME S2-PS, σ = 1e-4, banks at 4× the LR",
    "eeaz5uy1": "2: AME S2b-PS, σ = 0.01, no gate",
    "h53srjtk": "4: AME S2-PS + document mask, LEM replicate of `j6wxx6h2`",
    "igfkre78": "4: dense S1-D + document mask, LEM replicate of `k3xx6w71`",
    "chne4w91": "5: dense S1-D + QK-norm + KV shift",
    "8lqp6pk3": "5: dense S1-D + QK-norm",
    "aak55dd1": "5: dense S1-D + KV shift",
    "ezzyvpn8": "6: dense S1b-D one LR step up",
}

STANDARD_V1 = {
    "zs1bceoy": "AME v1",
    "6yx46ng1": "AME v1, rerun on entropy",
    "q2yrtd9t": "dense v1",
}


def baseline(r):
    text = f"AME v4, `dff` {cfg(r, 'common.dff')}" if is_ame(r) else "dense v3"
    if cfg(r, "world_size") == 4:
        text += ", 4-GPU twin" + (", rerun" if r["id"] == "8b4qlmnr" else "")
    return text


def gate(r):
    arm, dff = gate_arm(r), cfg(r, "common.dff")
    if not is_ame(r):
        return f"dense v3 + {arm}, `dff` {dff}" if arm else "dense v3, no gate"
    return f"AME v4 + {arm}, `dff` {dff}" if arm else f"control: AME v4, `dff` {dff}"


def kv(r):
    dff = cfg(r, "common.dff")
    if cfg(r, "common.attention.ame.gqka"):
        return f"`gqka`: values grouped, a key per query head; `dff` {dff}"
    return f"`gqa`: keys and values grouped as dense's; `dff` {dff}"


def width(r):
    return f"`bank_dhead` {cfg(r, 'common.attention.ame.bank_dhead')}"


# ---------------------------------------------------------------- notes

NOTES = {
    "x0xlqroj": "the dense h12 reference of later experiments; spike episode at steps 194–203",
    "6ldjhbyd": "stuck near a loss of 6 for 900 steps",
    "doi36p8k": "the AME h12 reference of later experiments",
    "eh2sjsh7": "the dense h16 reference",
    "hjw7znbz": "the AME h16 reference",
    "r86x2cjb": "spike at step 354",
    "1uld8i4r": "a bump at step 83, then 0.3 nats slower",
    "jyvd2cza": "killed by the `/home` quota; rerun `c7vyd1n7`",
    "zl5jv2n3": "10× slow on flex's IEEE fp32 kernel, cancelled; rerun `gcfv6q7a` with tf32x3",
    "dmgz7t9j": "requeued as `d1m3dhvk`",
    "ke0qz3b7": "requeued as `nykk0dd9`",
    "3yc7haqu": "spike episode around steps 390–408",
    "l0vosr68": "spike at steps 1,562–1,597",
    "ht7uhbe1": "spike at steps 746–770",
    "28sjg3ii": "died at its first eval (InductorError); rerun `k3xx6w71`",
    "ts67c0g3": "died at its first eval (InductorError); rerun `j6wxx6h2`",
    "f2418w3u": "8 spike episodes, the first at steps 141–198",
    "n14uvt1n": "5 spike episodes, the worst at steps 141–195; also settle run 3",
    "8p2c5mt3": "6 spike episodes, the first at steps 141–193",
    "fvyujh2k": "never scored in the grid's record",
    "c6pciyfb": "the grid's measured best",
    "sbr8nocc": "one spike episode, steps 234–256",
    "bltgdoyf": "one spike episode, steps 498–530",
    "15vi3h23": "one spike episode, steps 620–657",
    "zdmv3qci": "LEM file quota",
    "chne4w91": "LEM file quota",
    "eeaz5uy1": "LEM file quota",
    "h53srjtk": "LEM file quota",
    "igfkre78": "LEM file quota",
    "8lqp6pk3": "spike episode at steps 468–478",
    "ezzyvpn8": "102 spike steps from step 271 on, never recovered; LEM file quota",
    "zs1bceoy": "spike at steps 330–360; +0.077 against `zdmv3qci`",
    "q2yrtd9t": "+0.0075 against `chne4w91`",
    "6yx46ng1": "+0.0017 against `zdmv3qci`",
    "98hxvvhv": "spiked at step 153, one step after the LR peak",
    "8b4qlmnr": "spiked at steps 145–158",
    "pl7uweqs": "the h12 screen's control",
    "yp9nytah": "the h16 screen's control",
    "f61hxi18": "AME v5 at h12",
    "apwaw6a9": "AME v5 at h16",
    "to1rtqyu": "blew up, steps 442–650",
    "v1p7ci03": "blew up, steps 72–92",
    "1dtc1vj0": "blew up, steps 68–85",
    "btcsw2np": "blew up, steps 62–79",
    "pnmu6ro2": "blew up, steps 72–87",
    "4tapp9cq": "`to1rtqyu` one LR step lower",
    "wocvbgad": "`v1p7ci03` one LR step lower",
    "fer8n66g": "`1dtc1vj0` one LR step lower",
    "9bwy5oaa": "`btcsw2np` one LR step lower",
    "fxrmm486": "`pnmu6ro2` one LR step lower",
    "w2rs12pi": "Slurm TIMEOUT; judged on steps 3,060–3,559",
    "cdjiw2xs": "Slurm TIMEOUT; judged on steps 3,079–3,578",
    "763tfgy7": "blew up at step 148",
    "2nzbq4bj": "blew up at step 833; rerun on 1 GPU as `j2f7vqhz`",
    "j2f7vqhz": "1-GPU rerun of `2nzbq4bj`",
    "3zlmp3vn": "blew up at step 1,104",
    "rtag0aeg": "blew up (loss 31 near step 1,910)",
    "u2ps18mb": "blew up (loss 9.5 at step 1,399)",
    "0tr5d8zk": "spike at steps 280–283",
    "ebn5vv6k": "spike at steps 216–251; its repeat `tjuezl93` ends 0.059 lower",
    "tjuezl93": "repeat of `ebn5vv6k`",
}


def notes(r):
    parts = []
    if not completed(r):
        parts.append(
            f"stopped at step {r['summary'].get('_step', 0):,} of {steps(r):,}"
        )
    elif r["state"] != "finished":
        parts.append(f"W&B `{r['state']}` after the last step")
    if r["id"] in NOTES:
        parts.append(NOTES[r["id"]])
    if r["summary"].get("hellaswag/0") is not None:
        parts.append("lm-eval scores in W&B")
    return "; ".join(parts)


# ---------------------------------------------------------------- sections


def section(title, short, record, question, outcome, shared, variant, ids):
    return dict(
        title=title,
        short=short,
        record=record,
        question=question,
        outcome=outcome,
        shared=shared,
        variant=variant,
        ids=ids.split(),
    )


def by_id(d):
    return lambda r: d[r["id"]]


GATE_DOC = ["ame_attention_gate.md"]
SECTIONS = [
    section(
        "Stage 1: dense against the simplest AME",
        "Dense best at 2⁻⁸ (2.9824); AME without a position signal at 2⁻⁶, 1.28 behind",
        ["archive/stage_1_report.md", "archive/stage_runs.md"],
        "How far is AME without any position signal from dense, each at its best LR?",
        "Dense is best at 2⁻⁸ (2.9824), AME without a position signal at 2⁻⁶ (4.2656): 1.283 "
        "behind. Dense at 2⁻⁷ stuck near a loss of 6 for 900 steps. Stage 2 ran at 2⁻⁹ for both "
        "models, by Maciej's decision.",
        "AME banks at σ = 1 and the base LR, the defaults then.",
        stage_arm,
        "l7iznfkf 4k9jtp9b v34fc3g7 y451s5xq ovy19sqp x0xlqroj 6ldjhbyd ssdlz0nk h45qwv5g "
        "0cdw01vh ncfg11gm p5u294hj tuvcps1y 5bvmqr0l lr528luy lj0xg6yj vla8p16s",
    ),
    section(
        "Stage 2: AME's position signal and the KV shift",
        "ALiBi + KV shift (PS) best: 3.1250 at 2⁻⁸, +0.143 behind dense",
        ["archive/stage_2_report.md", "archive/stage_runs.md"],
        "Which does AME need: ALiBi, the KV shift, or both? And how does dense do without RoPE?",
        "ALiBi with the KV shift (PS) is the best AME at 2⁻⁹ and at 2⁻⁸. Its best is 3.1250 at "
        "2⁻⁸, +0.143 behind dense's best. Dense without RoPE: 3.3027 at 2⁻⁹, against 3.0244 "
        "with RoPE.",
        "AME banks at σ = 1 and the base LR.",
        stage_arm,
        "fqzr01mh 0rbp1bju z7f5bsuo r6lxbmtd 4fvk32q7 p1oslt5b ublx3ion doi36p8k zdlmmz7n "
        "egvqspym b93tal8j",
    ),
    section(
        "Stage 1b: Stage 1 at h16",
        "Dense best at 2⁻⁹ (2.7441)",
        ["archive/stage_1b_report.md", "archive/stage_runs.md"],
        "Dense and AME without a position signal at h16: the best LR of each.",
        "Dense is best at 2⁻⁹ (2.7441), at the grid's edge; 2⁻⁸ ran later as settle run 6 and "
        "never recovered from its spikes. AME without a position signal: 3.9746 at best, at 2⁻⁹.",
        "AME banks at σ = 1 and the base LR.",
        stage_arm,
        "7rd0xax5 8jm0qkjs eh2sjsh7 7ujg1z77 v76wb0e1 n15qni7a",
    ),
    section(
        "Stage 2b: Stage 2 at h16",
        "PS best at 2⁻⁸ (2.8594), +0.115 behind dense",
        ["archive/stage_2b_report.md", "archive/stage_runs.md"],
        "ALiBi, the KV shift and both, at h16.",
        "PS is best at 2⁻⁸ (2.8594), at the grid's edge: +0.115 behind dense's best.",
        "AME banks at σ = 1 and the base LR.",
        stage_arm,
        "le2dr3r6 eedqxi1j eeuebwsj c2tjvh5w kxt7oe48 rv4xqzap hjw7znbz",
    ),
    section(
        "Stage 1c: dense LR grid at h20",
        "Dense best at 2⁻⁹ (2.5059)",
        ["archive/stage_1c_report.md", "archive/stage_runs.md"],
        "Dense's best LR at h20.",
        "Best at 2⁻⁹ (2.5059); 2⁻¹⁰ gives 2.5098 and 2⁻⁸ 2.8252.",
        "4 GPUs.",
        stage_arm,
        "mona5up0 1x82rzby abtjvllm",
    ),
    section(
        "Stage 2c: AME (PS) LR grid at h20",
        "PS best at 2⁻⁸ (2.5596), +0.054 behind dense",
        ["archive/stage_2c_report.md", "archive/stage_runs.md"],
        "The best AME at h20, and its gap to dense.",
        "Best at 2⁻⁸ (2.5596), +0.054 behind dense's best. The gap shrinks with size: +0.143 "
        "(h12), +0.115 (h16), +0.054 (h20).",
        "AME banks at σ = 1 and the base LR; 4 GPUs, the banks sharded over them "
        "(`mem_parallel_size` 4).",
        stage_arm,
        "5xclzzfy g3gw9wru tg4h4g66 40cdf2te",
    ),
    section(
        "Efficiency-parity audit: do AME's speed-ups cost loss?",
        "No: AME's own efficiency changes cost nothing; 14 AME runs within 0.015",
        ["archive/ame_efficiency_parity_report.md"],
        "Do the efficiency changes that only AME has (A1–A7, among them the bf16 compute copy) "
        "change its loss, and does fp32 attention help AME more than dense? W&B project "
        "`nano-ame-parity`.",
        "No AME-only change is harmful. All 14 AME runs, six implementation variants, end within "
        "0.015 of each other. The six dense runs span 0.27: D-B1 spiked at step 354, and D-B3 "
        "trained 0.3 nats slower after a bump at step 83.",
        "AME is S2-PS, dense S1-D; banks at σ = 1 and the base LR.",
        by_id(PARITY),
        "u1zpx7lt s65ebe41 w4hmw00o jyvd2cza c7vyd1n7 1flt0emv t6cqf6fy zavr33un csqalshd "
        "lj95a1s3 3hdjxbzb 6nxdqwme zl5jv2n3 gcfv6q7a w34pnud9 hvq14082 r86x2cjb 0w2whzba "
        "1uld8i4r vzfga5w2 dmgz7t9j d1m3dhvk ke0qz3b7 nykk0dd9",
    ),
    section(
        "Bank gates, stage 1",
        "Gates seemed to gain 0.09–0.11; stage 2 traced it to the σ = 0.01 init",
        ["archive/ame_bank_gates_report.md"],
        "Do gates on the banks' share of an attention score help, with the banks at σ = 0.01?",
        "h12: ST, B2 and B3 tie for best, 0.09–0.11 below production (`doi36p8k`); B1 is last, "
        "+0.017. h16: ST leads, −0.108. Stage 2 traced the gain to the σ = 0.01 init. No gate "
        "was kept: ST, which at h16 still adds −0.048 beyond the init (settle run 2), was "
        "rejected on 2026-11-21 because it makes scores depend on more than ids and distance.",
        "AME S2-PS at 2⁻⁸, banks at the base LR.",
        bank_gate,
        "621sjn71 kgk0prvf 5w6p64bv l54pyyqp h85djd57 jwirkswo 3yc7haqu ug8g2i2x",
    ),
    section(
        "AME banks at 4× the LR",
        "Banks at 4× the LR: −0.031 (h12), −0.028 (h16); kept",
        ["archive/ame_improve_runs_report.md"],
        "Do the banks want a higher LR than the rest of the model?",
        "Yes: banks at 4× the LR gain −0.031 (h12) and −0.028 (h16). `bank_lr_ratio` 4 has been "
        "in the standard AME since v1 (2026-11-22).",
        "AME S2-PS at 2⁻⁸, σ = 1. Step counts by the formula of the time: 3,812 and 7,625.",
        lambda r: "S2-PS, banks at 4× the LR",
        "y5ogvt3k hn1qal9z",
    ),
    section(
        "Bank gates, stage 2: the init or the gate?",
        "σ = 0.01 with no gate gives all the gain (−0.0895)",
        ["archive/ame_bank_gates_stage2_report.md"],
        "Is stage 1's gain the gates' or the σ = 0.01 init's?",
        "The init's: σ = 0.01 with no gate gains −0.0895 against σ = 1 (`doi36p8k`), all of "
        "stage 1's gain. Every gate rejected.",
        "AME S2-PS at 2⁻⁸, banks at the base LR.",
        bank_gate,
        "kf4q4t4s 1dmp8l8w 5hzd2fte jc9flzsz",
    ),
    section(
        "Init ablation: a new init bundle",
        "New init rejected; AME's loss came from the Xavier embedding",
        [
            "archive/ame_init_exp.md",
            "archive/ame_init_embed_ablation.md",
            "archive/ame_init_pkmf_linears.md",
        ],
        "Does a new init help (Xavier embedding without weight decay, Xavier head and banks, "
        "pkmf's √(0.1/fan_in) `Linear`s), and which part hurts?",
        "The bundle lost at the references' LRs (paired gaps: dense h12 +1.271, AME h12 +0.014, "
        "dense h16 +0.213, AME h16 +0.032). With the old embedding back, AME tied (+0.012) and "
        "dense stayed +0.27 behind. AME's best LR then moved to 2⁻⁷, −0.0285 against the old "
        "init at its best, just beyond the tie band. pkmf-scale `Linear`s and head alone cost "
        "about +0.10 in both models. The bundle stayed rejected; its one gain, a small bank σ, "
        "reached the standard models as σ = 1e-4.",
        "Banks at the base LR.",
        by_id(INIT),
        "355fr6rn 3vpbp9oj ycwqa7k9 3lgj6lxg l0vosr68 ht7uhbe1 sho4z0q5 wbq7g4i8 s7r0rfv4 "
        "4oj9ysgv 4d5yuylb 6k0wn5s6 x7tg7dpf",
    ),
    section(
        "Document mask",
        "About −0.02 for +12% time per step; rejected 2026-11-21",
        ["archive/doc_mask_report.md"],
        "Does masking attention across the documents packed into a row help?",
        "About −0.02 in both models (replicated on LEM: settle run 4), for +12% time per step. "
        "Rejected by Maciej on 2026-11-21: unmasked packing is valid training.",
        "AME banks at σ = 1 and the base LR.",
        by_id(DOC_MASK),
        "28sjg3ii k3xx6w71 ts67c0g3 j6wxx6h2",
    ),
    section(
        "Bank σ grid: AME's bank init scale",
        "Plateau from σ = 1e-5 to 0.0178; σ = 1e-4 chosen",
        ["archive/ame_bank_sigma_grid.md"],
        "Over which range of the banks' init scale σ does AME train well?",
        "On a plateau from σ = 1e-5 to 0.0178: all ten σ there tie (−0.011 to +0.009 against "
        "σ = 0.01). Below it AME fails (1e-7 +0.064, 1e-8 +0.183, 1e-10 +0.442: the gradient "
        "clip bites on first-seen rows), and above it (0.0316 +0.070, 0.1 +0.080, σ = 1 +0.097). "
        "σ = 1e-4 chosen, mid-plateau: the code default under the QK-norm since 2026-11-25. "
        "σ = 1e-6 ran but was never scored.",
        "AME S2-PS, no gate, at 2⁻⁸, banks at the base LR. Names: `bank_sigma_m<100 × −log₁₀ σ>`.",
        lambda r: f"σ = {sigma(r)}",
        "f2418w3u n14uvt1n 8p2c5mt3 fvyujh2k a6hsdnzs fe0fadis c6pciyfb nq8vkgvu 7te9jv9u "
        "we6gxton tas6ri7w sbr8nocc plabns2v nlvvix9w bltgdoyf 15vi3h23",
    ),
    section(
        "Settle runs: the standard-model digest's open items",
        "Dense: KV shift −0.022, QK-norm a tie; dense h16 best at 2⁻⁹",
        ["archive/settle_runs_report.md"],
        "The open items of the standard-model digest, one run each (item 3 is the σ grid's "
        "1e-8 run).",
        "(1) Banks at 4× on top of σ = 1e-4: −0.008, a tie. (2) σ = 0.01 at h16: −0.080; ST adds "
        "−0.048 beyond it. (4) The document mask's gain replicates on LEM (−0.018 AME, −0.022 "
        "dense). (5) Dense: the KV shift carries the gain (−0.022), QK-norm is a tie (+0.013), "
        "both together −0.027. (6) Dense h16 at 2⁻⁸ never recovered from its spikes (+0.754): "
        "2⁻⁹ is its best LR.",
        "Banks at the base LR unless the row says otherwise.",
        by_id(SETTLE),
        "zdmv3qci eeaz5uy1 h53srjtk igfkre78 chne4w91 8lqp6pk3 aak55dd1 ezzyvpn8",
    ),
    section(
        "Standard models v1: the reproduction before the merge",
        "Dense reproduced; AME spiked, its rerun tied",
        ["archive/standard_models_report.md"],
        "Do the new `configs/standard/` reproduce the settle runs they were built from?",
        "Dense did (+0.0075 against `chne4w91`). AME spiked at steps 330–360 and failed (+0.077 "
        "against `zdmv3qci`); its rerun on entropy tied (+0.0017). Merged into `ame_main` as "
        "`7597f382` on 2026-11-22.",
        "Recipe v1: AME is settle run 1 (S2-PS, σ = 1e-4, banks at 4× the LR), dense is settle "
        "run 5's QK-norm + KV shift.",
        by_id(STANDARD_V1),
        "q2yrtd9t zs1bceoy 6yx46ng1",
    ),
    section(
        "Standard v2: each model part inits from its own seed (U11)",
        "v2 init ties v1",
        ["review_upgrades.md"],
        "Does recipe v2 (per-part init seeds, 2026-11-25) change the result?",
        "No, v2 ties v1: last-500 paired gap dense +0.0071, AME +0.0039.",
        "Recipe v2.",
        lambda r: "AME v2" if is_ame(r) else "dense v2",
        "p15ixjnf 4fknyjba",
    ),
    section(
        "Standard baselines: AME v4 against dense v3",
        "AME v4 trails dense: +0.070, +0.032, +0.047; 1 GPU ties 4",
        ["standard_baselines_report.md"],
        "AME against dense at every size, at the tuned LRs; and 1 GPU against 4.",
        "AME trails dense at every size: +0.070 (h12), +0.032 (h16; +0.033 on 4 GPUs), +0.047 "
        "(h20, against the dense run that did not spike). 1 GPU against 4 ties in all four pairs, "
        "within 0.003. Dense h20 at 2⁻⁹ spiked early in 2 of its 3 runs.",
        "Dense v3: GQA with RoPE, QK-norm and the KV shift. AME v4: banks with ALiBi, the KV "
        "shift and a sink, σ = 1e-4 at 4× the LR, the feed-forward widened by dmodel/3 to match "
        "dense's active parameters.",
        baseline,
        "m8iemgcw b4jgmwco l8anei0x euohd18e epfihxym 8etlkkts 98hxvvhv epkgui9l 8b4qlmnr "
        "na8p88rh vmoh0pel",
    ),
    section(
        "Attention gates A: the screen at h12",
        "`Aelem_sig` the only win (−0.029)",
        GATE_DOC,
        "Which gate helps AME: A on the heads' read before `W_O` (headwise or elementwise), B on "
        "the attention output, or both; sigmoid or SiLU?",
        "`Aelem_sig` is the only win (−0.029); four ties; three losses, each a blow-up "
        "(`Ahead_sig`, `Ahead_silu`, `B_silu`).",
        "`dff` re-matched so every arm keeps dense's active parameters.",
        gate,
        "pl7uweqs f61hxi18 n3lhpvy5 to1rtqyu v1p7ci03 r6f5azgc 1dtc1vj0 5kjz5zlw 368693is",
    ),
    section(
        "Attention gates B: the screen at h16",
        "`Aelem_sig` wins again (−0.035) and becomes AME v5",
        GATE_DOC,
        "The same nine arms at h16.",
        "`Aelem_sig` (−0.035) and `AelemB_sig` (−0.027) win; four ties; both SiLU-on-B arms blew "
        "up. Maciej chose `Aelem_sig` on 2026-12-01: the standard AME since 2026-12-07 (recipe "
        "v5, PR #207).",
        "As the h12 screen.",
        gate,
        "yp9nytah apwaw6a9 fsdq700c hrbsn8bo 3t9s3g85 qjclu1mx btcsw2np utx33tp9 pnmu6ro2",
    ),
    section(
        "Attention gates C: the blown-up arms one LR step lower",
        "No blow-ups at 2⁻⁹, and no gains",
        GATE_DOC,
        "Do the five arms that blew up train at 2⁻⁹?",
        "None blew up; against the control, 1 tie and 4 losses. The four SiLU runs end where "
        "their blown-up runs ended.",
        "As the screens.",
        gate,
        "4tapp9cq wocvbgad fer8n66g 9bwy5oaa fxrmm486",
    ),
    section(
        "Attention gates D: the LR of the gated AME",
        "Gated AME keeps 2⁻⁸",
        GATE_DOC,
        "Does the gated AME want another LR than 2⁻⁸?",
        "No, 2⁻⁸ stays best. h12: 2⁻⁷ +0.020 and 2⁻⁹ +0.044 (both timed out, judged on their "
        "last 500 steps). h16: 2⁻⁷ +0.035, 2⁻⁹ +0.076 (blew up).",
        "As the screens.",
        gate,
        "w2rs12pi cdjiw2xs gyfu6879 763tfgy7",
    ),
    section(
        "Attention gates E: the same gate on dense",
        "The gate ties on dense; not kept",
        GATE_DOC,
        "Does `Aelem_sig` help dense too, its `dff` matched?",
        "No. At the standard LRs it ties the ungated model (−0.006 h12, −0.003 h16). The gated "
        "dense model's best LR is 2⁻⁷ at both sizes, where it ties ungated dense too (−0.018, "
        "−0.0145; section F). 2⁻⁶ blew up at both sizes. Dense stays ungated; the gate is an "
        "option.",
        "Dense v3 + the gate.",
        gate,
        "3zlmp3vn mn4us9qy j2f7vqhz 2nzbq4bj wob2kyj6 rtag0aeg doma3i9b pwqbzk5k 41hy3cnn "
        "0zduqfn2",
    ),
    section(
        "Attention gates F: ungated dense at the gated model's LRs",
        "Dense's best LR is 2⁻⁷ at h12 and h16",
        GATE_DOC,
        "The ungated twins of section E's LRs (Maciej, 2026-12-05).",
        "Dense's best LR is 2⁻⁷ at h12 and h16, with the gate or without. The standard dense LRs "
        "(2⁻⁸ at h12, 2⁻⁹ at h16) trail it by 0.020 and 0.044. 2⁻⁶ blew up at h16.",
        "Dense v3. Its runs at the standard LRs are the standard baselines `m8iemgcw` (h12) and "
        "`l8anei0x` (h16).",
        gate,
        "1wz6e9kc pc13v40d u2ps18mb ykvdysy0 aomp869g",
    ),
    section(
        "AME KV-cache variants: half of dense's cache",
        "Half the cache costs about 0.02; `gqka` no better than `gqa`",
        ["ame_implementation.md"],
        "Can AME cache half of what dense caches? Options `gqa` and `gqka`, on `ame_main` "
        "since 2026-12-19.",
        "Half the cache costs about 0.02: `gqa` +0.017 and `gqka` +0.018 on average against "
        "AME v5; only `gqka` at h12 (+0.029) is outside the tie band. Separate keys (`gqka`) buy "
        "nothing over `gqa`.",
        "AME v5 (`Aelem_sig`) with H/2 value heads; `dff` re-matched. References: `f61hxi18` "
        "and `apwaw6a9`, from gate screens A and B.",
        kv,
        "0tr5d8zk oqir5gzy 8qox0xs1 v9310pxn",
    ),
    section(
        "AME bank width: the length of the query and key vectors",
        "4× the width: −0.019 (h12), −0.023 (h16) for about 2× the time",
        ["ame_implementation.md"],
        "How much does the banks' size move the loss? Option `bank_dhead`, on `ame_main` "
        "since 2026-12-19.",
        "Four times the width (256) gains −0.019 (h12) and −0.023 (h16) against 64, for about "
        "twice the training time. Twice the width ties; half costs 0.013–0.016.",
        "AME v5 (`Aelem_sig`), `dff` unchanged, the LR not re-tuned for the width. Width 64 is "
        "`f61hxi18` and `apwaw6a9`, from gate screens A and B.",
        width,
        "ap0107hf ebn5vv6k tjuezl93 sq3rfpsc y99416re 8w7uda6m o67pssfu",
    ),
]


# ---------------------------------------------------------------- render


def link(r):
    return f"[`{r['id']}`](https://wandb.ai/{ENTITY}/{r['project']}/runs/{r['id']})"


def model(r):
    return f"h{cfg(r, 'common.n_blocks')} {'AME' if is_ame(r) else 'dense'}"


def row(r, variant):
    ce = r["summary"].get("steps/final_ce")
    secs = r["summary"].get("_runtime")
    cells = [
        link(r),
        f"`{r['name']}`",
        model(r),
        variant(r),
        lr(r),
        where(r),
        created(r).strftime("%m-%d"),
        f"{secs / 3600:.1f}" if secs else "—",
        f"{ce:.4f}" if ce is not None else "—",
        notes(r),
    ]
    return "| " + " | ".join(cells) + " |"


def joined(values, order):
    return ", ".join(v for v in order if v in values)


HEADER = [
    "| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |",
    "|---|---|---|---|---|---|---|---:|---:|---|",
]


def place(runs):
    """The full-length runs by id, each checked to sit in exactly one section."""
    full = {
        r["id"]: r for r in runs if r["project"] in PROJECTS and steps(r) in FULL_STEPS
    }
    listed = [i for s in SECTIONS for i in s["ids"]]
    missing = sorted(set(full) - set(listed))
    unknown = sorted(set(listed) - set(full))
    twice = sorted({i for i in listed if listed.count(i) > 1})
    if missing or unknown or twice:
        sys.exit(
            f"unclassified full runs: {[(i, full[i]['name']) for i in missing]}\n"
            f"listed but not full runs in W&B: {unknown}\nlisted twice: {twice}"
        )
    return full


def is_old(full, s):
    """True when the section's runs were scored on the old held-out set (eras A and B)."""
    eras = {era(full[i]) for i in s["ids"]}
    if "C" in eras and len(eras) > 1:
        sys.exit(f"{s['title']!r} mixes the old and the current held-out set")
    return "C" not in eras


WHAT_IS_HERE = (
    f"- **What is here:** every run in W&B `{ENTITY}/nano-ame` and `{ENTITY}/nano-ame-parity` "
    "configured for its size's whole token budget, at batch 512 × 2,048 tokens: h12 3,815 steps "
    "(4B tokens), h16 7,630 (8B), h20 15,259 (16B)."
)
WHAT_IS_NOT = (
    "- **What is not:** any run configured for fewer steps (smoke and short tests), the MFU "
    "benchmarks (`nano-mfu-audit`), and `llm-random-test`, which holds other people's runs (e.g. "
    "Janek's `h16_chinchilla`, at sequence length 1,024) and test runs."
)
COLUMNS = (
    "- **Columns:** LR is 2⁻ⁿ, with AME's banks in brackets when they train faster. *Where* is "
    "the cluster and GPU count; *Start* the day the run began (CET, 2026); *Hours* the W&B "
    "runtime. `final_ce` is the held-out loss at the end, rounded through bf16: ±0.008 a run."
)


def render(full, sections, old):
    runs = [full[i] for s in sections for i in s["ids"]]
    done = sum(map(completed, runs))
    first = min(map(created, runs))
    last = max(map(created, runs))
    today = datetime.datetime.now(CET)
    span = f"{first:%Y-%m-%d} → {last:%Y-%m-%d}"
    counts = (
        f"{len(runs)} runs, {done} trained to their last step and "
        f"{len(runs) - done} stopped early"
    )
    script = "[full_training_runs.py](../scripts/full_training_runs.py)"
    if old:
        out = [
            "# Full trainings of the dense and AME models: the old held-out set",
            "",
            f"**Status: historical, complete for {span}: {counts}.** No run can join: the old "
            "held-out set left `ame_main` on 2026-11-27 (PR #200). The runs since are in "
            f"[full_training_runs.md](full_training_runs.md). Generated from W&B on "
            f"{today:%Y-%m-%d} by {script}.",
            "",
            "- **Why a separate file:** these runs were scored on the old held-out set: the "
            "corpus's last 262,144 rows, a single crawl that is easier than the training text. "
            "At h12 their `final_ce` sits 0.08 (AME) to 0.10 (dense) below the run's train loss "
            "over its last 500 steps; on the current set it sits 0.03–0.04 above. So the same "
            "model reads 0.12 (AME) to 0.13 (dense) lower here. AME's v1 recipe (`zdmv3qci`) and "
            "AME v4 (`b4jgmwco`) both end training at a train loss of 3.11, with `final_ce` 3.0312 "
            "here against 3.1445 on the current set. **Compare these runs with the current ones "
            "by train loss, never by `final_ce`.** Train loss against `final_ce`, old set: AME "
            "`zdmv3qci`, `6yx46ng1`, `4fknyjba`, dense `chne4w91`, `q2yrtd9t`, `p15ixjnf`; "
            "current set: AME `b4jgmwco`, `pl7uweqs`, `f61hxi18`, dense `m8iemgcw` (W&B, "
            "2026-12-18).",
            WHAT_IS_HERE + " All have seed 123, except S2-N (124).",
            WHAT_IS_NOT,
            COLUMNS,
            "- **Eras** ([comparing-runs.md](../concepts/comparing-runs.md#which-runs-pair)):",
            "  - **A**, 2026-11-06 → 11-22: the experiment runs and standard v1. One init; runs "
            "pair at equal seed, batch and sequence length.",
            "  - **B**, 2026-11-26: standard v2, each model part initialized from its own seed. "
            "`final_ce` compares with A; a paired gap shares A's data order but not its init.",
            "- **The gaps in the outcomes** are the records' numbers. Mostly they are paired "
            "gaps: the mean train-loss difference over the last 500 steps of two runs that pair. "
            "The bank gates use the common evaluator (the unrounded held-out loss). Either can "
            "differ from the tables' `final_ce` differences by 0.01–0.02. Within 0.022 is a tie "
            "(AME h12's band; dense has none measured).",
        ]
    else:
        out = [
            "# Full trainings of the dense and AME models: the current held-out set",
            "",
            f"**Status: complete for {span}: {counts}.** Generated from W&B on "
            f"{today:%Y-%m-%d} by {script}, which stops on any full-length run it cannot place: "
            "to add new runs, list them there and run it again.",
            "",
            WHAT_IS_HERE
            + " Every run here is scored on the current held-out set: the end of "
            "each of FineWeb's 64 equal segments (PR #200, on `ame_main` since 2026-11-27). All "
            "have seed 123.",
            "- **The runs before 2026-11-27** are in "
            "[full_training_runs_old.md](full_training_runs_old.md). They were scored on the old "
            "held-out set, where the same model's `final_ce` reads 0.12–0.13 lower: compare them "
            "with these by train loss, never by `final_ce`.",
            WHAT_IS_NOT,
            COLUMNS,
            "- **The gaps in the outcomes** are the records' paired gaps: the mean train-loss "
            "difference over the last 500 steps of two runs that pair "
            "([comparing-runs.md](../concepts/comparing-runs.md)). They can differ from the "
            "tables' `final_ce` differences by 0.01–0.02. Within 0.022 is a tie (AME h12's band; "
            "dense has none measured).",
        ]
    era_col = ["Era"] if old else []
    out += [
        "",
        "## Experiments",
        "",
        "| "
        + " | ".join(["#", "Experiment", *era_col, "Models", "Sizes", "Dates", "Runs"])
        + " | Outcome |",
        "|---:|---|" + "---|" * (len(era_col) + 5),
    ]
    for k, s in enumerate(sections, 1):
        rs = [full[i] for i in s["ids"]]
        s["era"] = joined({era(r) for r in rs}, "ABC")
        models = joined({model(r).split()[1] for r in rs}, ["dense", "AME"])
        sizes = joined({model(r).split()[0] for r in rs}, ["h12", "h16", "h20"])
        dates = sorted({f"{created(r):%m-%d}" for r in rs})
        dates = dates[0] if len(dates) == 1 else f"{dates[0]} → {dates[-1]}"
        n_done = sum(map(completed, rs))
        count = (
            f"{n_done}"
            if n_done == len(rs)
            else f"{n_done} + {len(rs) - n_done} stopped"
        )
        cells = [str(k), f"[{s['title']}](#e{k})", *([s["era"]] if old else [])]
        cells += [models, sizes, dates, count, s["short"]]
        out.append("| " + " | ".join(cells) + " |")
    for k, s in enumerate(sections, 1):
        records = ", ".join(f"[{os.path.basename(p)}]({p})" for p in s["record"])
        setup = f"**Era {s['era']}.**" if old else "**Setup:**"
        out += [
            "",
            f'<a id="e{k}"></a>',
            "",
            f"## {k}. {s['title']}",
            "",
            f"- **Question:** {s['question']}",
            f"- **Outcome:** {s['outcome']}",
            f"- {setup} {s['shared']}",
            f"- **Record:** {records}",
            "",
            *HEADER,
        ]
        out += [row(full[i], s["variant"]) for i in s["ids"]]
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cache", help="JSON-lines file of the W&B pull")
    parser.add_argument("--notes-dir", default=NOTES_DIR)
    args = parser.parse_args()
    full = place(load(args.cache))
    for old in (False, True):
        sections = [s for s in SECTIONS if is_old(full, s) == old]
        path = os.path.join(args.notes_dir, FILES[old])
        with open(path, "w") as f:
            f.write(render(full, sections, old))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
