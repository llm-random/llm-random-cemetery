"""The probes of documents/notes/context_extension.md (B6): P1, P2a, P2b, P3.

For an export at a length and setting as scripts/eval_context.py takes them:

- P1, copy at distance: 32 distinct cue ids S planted so that S ends d tokens before
  the context's end; the context ends with S again, and its last 16 tokens are the
  targets. Scored: top-1 accuracy and mean log-probability of the 16 targets.
- P2a, recall with one-token keys: 16 pairs `a_i v_i`; the queried pair's value sits
  d tokens before the target; the context ends with `a_j`, the target is `v_j`.
  Scored: whether `v_j` is the most likely of the 16 values (chance 1/16), and its
  log-probability.
- P2b, recall with two-token keys sharing their last token: as P2a with triples
  `a_i b v_i`, one shared `b`; the context ends with `a_j b`.
- P3, passkey: the format of Mohtashami & Jaggi (arXiv 2305.16300, section 4.2), with
  the key at a depth of the filler. A hit when the first integer of the greedy
  continuation (up to 8 tokens) is the key; also the mean log-probability of the
  key's tokens after the prompt. The prompt has at most `context - 8` tokens.

P1 and P2 are set in held-out text: sample s of every distance takes the same long
eval window (a seeded permutation), and its cues are ids of the cue pool (seen at
least 10,000 times in pretraining, by a `token_counts.pt`) that occur nowhere in that
window. P3 uses the published filler and the GPT-NeoX tokenizer. Every sample comes
from `np.random.default_rng([seed, probe, d, s])`, so models are scored on the same
samples; each probe's samples are hashed into the record to check that.

Writes <out>/<W&B id>/<tag>.probes.json and <tag>.probes.npz (per-sample results).

    python scripts/eval_probes.py --export <export> --out <D>/eval \\
        --sequence-length 8193 --data <D>/data/long_eval_8193.u16 \\
        --token-counts <0tr5d8zk export>/token_counts.pt --slopes rebuilt
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_context import add_model_arguments, open_model, read_windows  # noqa: E402

from src.core.long_context import merge_record, provenance  # noqa: E402

PROBES = ("P1", "P2a", "P2b", "P3")
PROBE_CODES = {"P1": 1, "P2a": 2, "P2b": 3, "P3": 4}
DISTANCES = (256, 1024, 2048, 4096, 7168, 15360, 30720)
PASSKEY_CONTEXTS = (2048, 4096, 8192, 16384, 32768)
DEPTHS = (0.1, 0.3, 0.5, 0.7, 0.9)
EOS = 0  # GPT-NeoX's <|endoftext|>: never a cue

P1_CUE = 32
P1_TARGETS = 16
P2_PAIRS = 16
PASSKEY_NEW_TOKENS = 8

PASSKEY_INTRO = (
    "There is an important info hidden inside a lot of irrelevant text. Find it and "
    "memorize them. I will quiz you about the important information there."
)
PASSKEY_FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and "
    "back again."
)
PASSKEY_QUESTION = "What is the pass key? The pass key is"


def rng_for(seed, probe, d, sample):
    return np.random.default_rng([seed, PROBE_CODES[probe], int(d), int(sample)])


def cue_pool(token_counts_path, min_count=10000):
    """The token ids seen at least `min_count` times, but the end-of-text id."""
    counts = torch.load(token_counts_path, weights_only=False)["occurrences"]
    ids = torch.nonzero(counts >= min_count).flatten().numpy().astype(np.int64)
    return ids[ids != EOS]


def unused(pool, window):
    return pool[~np.isin(pool, window)]


def window_order(seed, probe, count, samples):
    """Which window each sample of a probe takes, the same at every distance."""
    if samples > count:
        raise ValueError(f"{samples} samples need {samples} windows; there are {count}")
    return np.random.default_rng([seed, PROBE_CODES[probe]]).permutation(count)[
        :samples
    ]


# ---------------------------------------------------------------------------
# Construction


def p1_sample(window, pool, d, rng):
    """(x, cue): the window x_0 ... x_n with the cue planted to end at n - d and
    repeated at the end. The targets are x_{n-15} ... x_n."""
    x = np.array(window, dtype=np.int64)
    n = len(x) - 1
    end = n - d
    if end - P1_CUE + 1 < 0 or end > n - P1_CUE:
        raise ValueError(f"P1: d = {d} does not fit {n} inputs")
    cue = rng.choice(unused(pool, x), size=P1_CUE, replace=False)
    x[end - P1_CUE + 1 : end + 1] = cue
    x[n - P1_CUE + 1 :] = cue
    return x, cue


def _starts(n, width, count, taken, rng):
    """`count` random starts of `width`-token groups in [0, n - width], not touching
    the positions already taken (an array, updated)."""
    starts = []
    for _ in range(100000):
        if len(starts) == count:
            return starts
        p = int(rng.integers(0, n - width + 1))
        if not taken[p : p + width].any():
            taken[p : p + width] = True
            starts.append(p)
    raise ValueError("P2: no room for the pairs")


def p2_sample(window, pool, d, rng, shared=False):
    """(x, keys, values, j): 16 groups `a_i v_i` (or `a_i b v_i`) in the window, the
    queried group's value at n - d, and the query `a_j` (`a_j b`) right before the
    target x_n = v_j."""
    x = np.array(window, dtype=np.int64)
    n = len(x) - 1
    width = 3 if shared else 2
    value_at = n - d
    start = value_at - (width - 1)
    query = n - (width - 1)  # where the final a_j goes
    if start < 0 or value_at >= query:
        raise ValueError(f"P2: d = {d} does not fit {n} inputs")
    ids = rng.choice(
        unused(pool, x), size=2 * P2_PAIRS + (1 if shared else 0), replace=False
    )
    keys, values = ids[:P2_PAIRS], ids[P2_PAIRS : 2 * P2_PAIRS]
    j = int(rng.integers(0, P2_PAIRS))
    taken = np.zeros(n + 1, bool)
    taken[start : start + width] = True
    taken[query:] = True
    others = _starts(n, width, P2_PAIRS - 1, taken, rng)
    for i in range(P2_PAIRS):
        p = start if i == j else others.pop()
        x[p] = keys[i]
        if shared:
            x[p + 1] = ids[-1]
        x[p + width - 1] = values[i]
    x[query] = keys[j]
    if shared:
        x[n - 1] = ids[-1]
    x[n] = values[j]
    return x, keys, values, j


def passkey_text(n_filler, depth, key):
    garbage = " ".join([PASSKEY_FILLER] * (n_filler // len(PASSKEY_FILLER) + 2))
    before = int(n_filler * depth)
    info = f"The pass key is {key}. Remember it. {key} is the pass key."
    return "\n".join(
        [
            PASSKEY_INTRO,
            garbage[:before],
            info,
            garbage[: n_filler - before],
            PASSKEY_QUESTION,
        ]
    )


def encode(tokenizer, text):
    return list(tokenizer.encode(text, add_special_tokens=False))


def filler_chars(tokenizer, context, depth):
    """The most filler characters whose prompt, with a five-digit key, has at most
    `context - 8` tokens."""
    budget = context - PASSKEY_NEW_TOKENS
    low, high = 0, 8 * context
    while low < high:
        middle = (low + high + 1) // 2
        if len(encode(tokenizer, passkey_text(middle, depth, 50000))) <= budget:
            low = middle
        else:
            high = middle - 1
    return low


def p3_sample(tokenizer, context, depth, n_filler, rng):
    """(prompt ids, key, answer ids)."""
    key = int(rng.integers(1, 50001))
    while True:
        prompt = encode(tokenizer, passkey_text(n_filler, depth, key))
        if len(prompt) <= context - PASSKEY_NEW_TOKENS:
            break
        n_filler -= 16
    return prompt, key, encode(tokenizer, f" {key}")


# ---------------------------------------------------------------------------
# Scoring


def model_device(loaded):
    return next(loaded.model.parameters()).device


@torch.no_grad()
def logits_at(loaded, ids, positions):
    """Logits [B, m, V] at `positions` [B, m] of `ids` [B, T], fp32: the head runs
    on those positions only (it is per position)."""
    model = loaded.model
    with loaded.forward_context():
        hidden = model.encoder(model.embedding(ids), ids)
        rows = torch.arange(ids.shape[0], device=ids.device)[:, None]
        logits = model.head(hidden[rows, positions])
    return logits.float()


def score_p1(loaded, xs):
    """Per sample: the top-1 accuracy and mean log-probability of the 16 targets."""
    ids = torch.as_tensor(np.stack(xs), device=model_device(loaded))
    n = ids.shape[1] - 1
    positions = torch.arange(n - P1_TARGETS, n, device=ids.device)
    positions = positions.expand(ids.shape[0], -1)
    logits = logits_at(loaded, ids[:, :n], positions)
    targets = ids[:, n - P1_TARGETS + 1 :]
    logprob = logits.log_softmax(-1).gather(-1, targets[..., None])[..., 0]
    correct = (logits.argmax(-1) == targets).float()
    return correct.mean(1).cpu().numpy(), logprob.mean(1).cpu().numpy()


def score_p2(loaded, xs, values, answers):
    """Per sample: whether the answer is the most likely of the 16 values, and its
    log-probability."""
    ids = torch.as_tensor(np.stack(xs), device=model_device(loaded))
    n = ids.shape[1] - 1
    positions = torch.full((ids.shape[0], 1), n - 1, device=ids.device)
    logits = logits_at(loaded, ids[:, :n], positions)[:, 0]
    logprobs = logits.log_softmax(-1)
    values = torch.as_tensor(np.stack(values), device=ids.device)
    answers = torch.as_tensor(answers, device=ids.device)
    picked = logprobs.gather(-1, values).argmax(-1)
    hit = (picked == answers).float()
    target = values.gather(-1, answers[:, None])[:, 0]
    return hit.cpu().numpy(), logprobs.gather(-1, target[:, None])[:, 0].cpu().numpy()


def score_p3(loaded, tokenizer, prompts, keys, answers):
    """Per sample: a hit (the greedy continuation's first integer is the key) and the
    mean log-probability of the key's tokens."""
    device = model_device(loaded)
    count = len(prompts)
    lengths = [len(p) for p in prompts]
    width = max(
        len(p) + max(len(a), PASSKEY_NEW_TOKENS) for p, a in zip(prompts, answers)
    )
    ids = torch.zeros((count, width), dtype=torch.long, device=device)
    for b, (prompt, answer) in enumerate(zip(prompts, answers)):
        ids[b, : len(prompt)] = torch.as_tensor(prompt)
        ids[b, len(prompt) : len(prompt) + len(answer)] = torch.as_tensor(answer)
    # Teacher-forced: the key's tokens after the prompt. Causal, so the padding
    # after a row's own tokens changes nothing before it.
    longest = max(len(a) for a in answers)
    positions = torch.tensor(
        [
            [lengths[b] - 1 + min(k, len(answers[b]) - 1) for k in range(longest)]
            for b in range(count)
        ],
        device=device,
    )
    logprobs = logits_at(loaded, ids, positions).log_softmax(-1)
    key_logprob = []
    for b, answer in enumerate(answers):
        picked = logprobs[b, torch.arange(len(answer)), torch.as_tensor(answer)]
        key_logprob.append(picked.mean().item())
    # Greedy, up to 8 tokens.
    generated = [[] for _ in range(count)]
    for step in range(PASSKEY_NEW_TOKENS):
        at = torch.tensor(
            [[lengths[b] + step - 1] for b in range(count)], device=device
        )
        upto = max(lengths) + step
        token = logits_at(loaded, ids[:, :upto], at)[:, 0].argmax(-1)
        for b in range(count):
            ids[b, lengths[b] + step] = token[b]
            generated[b].append(int(token[b]))
    hits = []
    for b in range(count):
        found = re.search(r"\d+", tokenizer.decode(generated[b]))
        hits.append(float(found is not None and int(found.group()) == keys[b]))
    return np.array(hits), np.array(key_logprob), generated


def wilson(p, n, z=1.96):
    """The Wilson 95% interval of a proportion p over n trials."""
    if n == 0:
        return None
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(max(p * (1 - p), 0.0) / n + z * z / (4 * n * n))
    return [centre - half / denominator, centre + half / denominator]


def digest(arrays):
    h = hashlib.sha256()
    for array in arrays:
        h.update(np.ascontiguousarray(np.asarray(array, dtype=np.int64)).tobytes())
    return h.hexdigest()


def by_distance(distances, hit, logprob, samples, accuracy_name):
    table = {}
    for k, d in enumerate(distances):
        p = float(hit[k].mean())
        table[str(d)] = {
            accuracy_name: p,
            "wilson": wilson(p, samples),
            "logprob": float(logprob[k].mean()),
            "samples": samples,
        }
    passed = [d for d in distances if table[str(d)][accuracy_name] >= 0.5]
    return table, (max(passed) if passed else None)


def run_p1_p2(loaded, probe, windows, pool, distances, samples, seed, batch):
    order = window_order(seed, probe, len(windows), samples)
    hit = np.zeros((len(distances), samples))
    logprob = np.zeros((len(distances), samples))
    built = []
    for k, d in enumerate(distances):
        rows, values, answers = [], [], []
        for s in range(samples):
            rng = rng_for(seed, probe, d, s)
            window = np.asarray(windows[order[s]], dtype=np.int64)
            if probe == "P1":
                x, _ = p1_sample(window, pool, d, rng)
            else:
                x, _, value_ids, j = p2_sample(window, pool, d, rng, probe == "P2b")
                values.append(value_ids)
                answers.append(j)
            rows.append(x)
        built.extend(rows)
        for start in range(0, samples, batch):
            stop = min(start + batch, samples)
            if probe == "P1":
                h, lp = score_p1(loaded, rows[start:stop])
            else:
                h, lp = score_p2(
                    loaded, rows[start:stop], values[start:stop], answers[start:stop]
                )
            hit[k, start:stop], logprob[k, start:stop] = h, lp
    return hit, logprob, digest(built), order


def run_p3(loaded, tokenizer, contexts, depths, samples, seed, batch):
    hit = np.zeros((len(contexts), len(depths), samples))
    logprob = np.zeros_like(hit)
    built, cells = [], {}
    for c, context in enumerate(contexts):
        for k, depth in enumerate(depths):
            n_filler = filler_chars(tokenizer, context, depth)
            made = [
                p3_sample(
                    tokenizer,
                    context,
                    depth,
                    n_filler,
                    rng_for(seed, "P3", context * 1000 + round(depth * 100), s),
                )
                for s in range(samples)
            ]
            for prompt, key, answer in made:
                built.extend([prompt, [key], answer])
            for start in range(0, samples, batch):
                part = made[start : start + batch]
                h, lp, _ = score_p3(
                    loaded,
                    tokenizer,
                    [m[0] for m in part],
                    [m[1] for m in part],
                    [m[2] for m in part],
                )
                hit[c, k, start : start + len(part)] = h
                logprob[c, k, start : start + len(part)] = lp
            cells[f"{context}/{depth}"] = {
                "hits": float(hit[c, k].mean()),
                "wilson": wilson(float(hit[c, k].mean()), samples),
                "logprob": float(logprob[c, k].mean()),
                "prompt_tokens": [
                    min(len(m[0]) for m in made),
                    max(len(m[0]) for m in made),
                ],
            }
    h = hashlib.sha256()
    for item in built:
        h.update(np.asarray(item, dtype=np.int64).tobytes())
    by_context = {}
    for c, context in enumerate(contexts):
        p = float(hit[c].mean())
        by_context[str(context)] = {
            "hits": p,
            "wilson": wilson(p, hit[c].size),
            "logprob": float(logprob[c].mean()),
        }
    passed = [x for x in contexts if by_context[str(x)]["hits"] >= 0.5]
    return hit, logprob, h.hexdigest(), cells, by_context, passed


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")


def main(argv=None, tokenizer=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_model_arguments(parser)
    parser.add_argument("--data", help="long_eval_<L>.u16: the filler of P1 and P2")
    parser.add_argument("--token-counts", help="token_counts.pt: the cue pool")
    parser.add_argument("--pool-min-count", type=int, default=10000)
    parser.add_argument("--probes", nargs="+", default=list(PROBES), choices=PROBES)
    parser.add_argument("--distances", type=int, nargs="+")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--contexts", type=int, nargs="+", help="P3's context lengths")
    parser.add_argument("--depths", type=float, nargs="+", default=list(DEPTHS))
    parser.add_argument("--passkey-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args(argv)

    started = time.time()
    at, folder, tag, identity = open_model(args)
    n = at.sequence_length - 1
    record_path = os.path.join(folder, f"{tag}.probes.json")
    merge_record(record_path, identity, "model", at.describe())
    npz_path = os.path.join(folder, f"{tag}.probes.npz")
    arrays = dict(np.load(npz_path)) if os.path.exists(npz_path) else {}

    wanted_p12 = [p for p in args.probes if p != "P3"]
    if wanted_p12:
        if not (args.data and args.token_counts):
            parser.error("P1 and P2 need --data and --token-counts")
        windows = read_windows(args.data, at.sequence_length)
        pool = cue_pool(args.token_counts, args.pool_min_count)
        distances = args.distances or [d for d in DISTANCES if d <= n - 64]
        for probe in wanted_p12:
            hit, logprob, sha, order = run_p1_p2(
                at.loaded,
                probe,
                windows,
                pool,
                distances,
                args.samples,
                args.seed,
                args.batch_size,
            )
            name = "accuracy" if probe == "P1" else "hits"
            table, largest = by_distance(distances, hit, logprob, args.samples, name)
            arrays.update(
                {
                    f"{probe}_hit": hit,
                    f"{probe}_logprob": logprob,
                    f"{probe}_distances": np.asarray(distances),
                    f"{probe}_windows": order,
                }
            )
            merge_record(
                record_path,
                identity,
                probe,
                {
                    "by_distance": table,
                    "largest_passed": largest,
                    "samples_sha256": sha,
                    "seed": args.seed,
                    "cue_pool": {
                        "token_counts": os.path.abspath(args.token_counts),
                        "min_count": args.pool_min_count,
                        "ids": int(len(pool)),
                    },
                    "data": os.path.abspath(args.data),
                    **provenance(),
                },
            )
            print(f"{probe}: largest d passed {largest}; {json.dumps(table)}")

    if "P3" in args.probes:
        tokenizer = tokenizer or load_tokenizer()
        contexts = args.contexts or [c for c in PASSKEY_CONTEXTS if c <= n]
        hit, logprob, sha, cells, by_context, passed = run_p3(
            at.loaded,
            tokenizer,
            contexts,
            args.depths,
            args.passkey_samples,
            args.seed,
            args.batch_size,
        )
        arrays.update(
            {
                "P3_hit": hit,
                "P3_logprob": logprob,
                "P3_contexts": np.asarray(contexts),
                "P3_depths": np.asarray(args.depths),
            }
        )
        merge_record(
            record_path,
            identity,
            "P3",
            {
                "by_context": by_context,
                "cells": cells,
                "largest_passed": max(passed) if passed else None,
                "samples_sha256": sha,
                "seed": args.seed,
                **provenance(),
            },
        )
        print(f"P3: {json.dumps(by_context)}")

    os.makedirs(folder, exist_ok=True)
    np.savez_compressed(npz_path, **arrays)
    print(f"wrote {record_path} in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
