"""Windows from FineWeb-Edu's long documents, for a context extension.

documents/notes/context_extension.md, "Data: the long rows" (B3). For a length T:

- **train windows**, from the train split (the trainer's holdout cut). Each of the
  64 segments is scanned from the middle of its train rows: the pretraining
  loader reads its shards from their start and no run reached the middle. The
  scan goes in rounds of --chunk rows per segment, the same rows in every
  segment, until --target-ratio x --needed windows are found. A document of at
  least T tokens gives one window of T tokens at a random offset, drawn from a
  generator seeded by (seed, row); the windows are then shuffled (seed).
- **eval windows**, from every held-out row (holdout eval): a document of at least
  T tokens gives the window from its start.

Tokenized exactly as training does (src.core.datasets.gpt_neox_tokenize_fn: the
text plus <|endoftext|>). A cheap filter on characters comes first: a document of
fewer than --min-chars-per-token x T characters is not tokenized. The census (the
first round's rows and all eval rows, tokenized in full) counts how many
documents of T tokens that filter would drop.

Writes into --out, for T = --length:
  long_train_<T>.u16, long_eval_<T>.u16   uint16 [windows, T], row-major
  long_train_<T>.json, long_eval_<T>.json what was scanned and found, the seeds,
                                          the code commit and the census
  long_eval_<T>.rows.npy                  the dataset row of each eval window

Run it as a CPU job (documents/notes/context_extension.md, S1): it reads tens of
GB and must not run on a login node.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# FineWebEduDataset.NUM_SHARDS and the holdout_rows every config sets.
NUM_SEGMENTS = 64
HOLDOUT_ROWS = 262144
CENSUS_THRESHOLDS = (2049, 4097, 8193, 16385, 32769, 65537)
VOCAB_LIMIT = 1 << 16  # uint16

_STATE = {}


def segment_bounds(total, n_segments=NUM_SEGMENTS, holdout_rows=HOLDOUT_ROWS):
    """(start, cut, end) per segment: rows [start, cut) are train, [cut, end) eval.

    FineWebEduDataset._holdout_split's cut: HF's contiguous `shard` (div, mod of the
    row count) and the end of each segment held out.
    """
    div, mod = divmod(total, n_segments)
    per, extra = divmod(holdout_rows, n_segments)
    bounds = []
    for index in range(n_segments):
        start = div * index + min(index, mod)
        length = div + (1 if index < mod else 0)
        cut = length - per - (1 if index < extra else 0)
        bounds.append((start, start + cut, start + length))
    return bounds


def window_offset(seed, row, length, size):
    """Where a document's train window starts: uniform over the whole windows."""
    return int(np.random.default_rng([seed, row]).integers(0, length - size + 1))


def scan(task):
    """One segment's rows [lo, hi): the windows of documents of at least T tokens.

    `kind` "train" takes a window at a random offset, "eval" the document's start.
    With `census`, every row is tokenized for its length.
    """
    import pyarrow.compute as pc

    kind, segment, lo, hi, size, min_chars, seed, census = task
    texts = _STATE["table"].slice(lo, hi - lo).column("text")
    chars = pc.utf8_length(texts).to_numpy(zero_copy_only=False)
    keep = np.nonzero(chars >= min_chars)[0]
    tokenize = _STATE["tokenize"]
    windows, rows = [], []
    if len(keep):
        kept = texts.take(keep).to_pylist()
        for index, ids in zip(keep, tokenize({"text": kept})["input_ids"]):
            if len(ids) < size:
                continue
            row = lo + int(index)
            start = window_offset(seed, row, len(ids), size) if kind == "train" else 0
            window = np.asarray(ids[start : start + size], dtype=np.int64)
            if window.max() >= VOCAB_LIMIT:
                raise ValueError(f"token id {window.max()} does not fit uint16")
            windows.append(window.astype(np.uint16))
            rows.append(row)
    result = {
        "kind": kind,
        "segment": segment,
        "lo": lo,
        "hi": hi,
        "windows": windows,
        "rows": rows,
    }
    if census:
        result["lengths"] = np.asarray(
            tokenize.lengths(texts.to_pylist()), dtype=np.int64
        )
        result["chars"] = chars
    return result


def census_of(lengths, chars, size, min_chars):
    lengths = np.concatenate(lengths)
    chars = np.concatenate(chars)
    total_tokens = int(lengths.sum())
    out = {"documents": int(len(lengths)), "tokens": total_tokens, "at_least": {}}
    for threshold in CENSUS_THRESHOLDS:
        long = lengths >= threshold
        out["at_least"][str(threshold)] = {
            "documents": int(long.sum()),
            "share_of_documents": float(long.mean()) if len(lengths) else 0.0,
            "share_of_tokens": (
                float(lengths[long].sum() / total_tokens) if total_tokens else 0.0
            ),
        }
    out["documents_of_T_tokens_dropped_by_the_character_filter"] = int(
        ((lengths >= size) & (chars < min_chars)).sum()
    )
    out["characters_per_token"] = float(chars.sum() / max(total_tokens, 1))
    return out


def code_commit():
    try:
        return subprocess.run(
            ["git", "-C", REPO, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001 -- an exported tree has no .git
        return os.environ.get("CODE_COMMIT", "unknown")


def write(out_dir, name, windows, size, meta):
    path = os.path.join(out_dir, f"{name}_{size}.u16")
    array = (
        np.stack(windows) if windows else np.zeros((0, size), dtype=np.uint16)
    ).astype(np.uint16)
    tmp = path + ".tmp"
    array.tofile(tmp)
    os.replace(tmp, path)
    meta = {**meta, "file": os.path.basename(path), "shape": list(array.shape)}
    with open(os.path.join(out_dir, f"{name}_{size}.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", required=True, help="FineWeb's train directory")
    parser.add_argument("--out", required=True)
    parser.add_argument("--length", type=int, required=True, help="T, e.g. 8193")
    parser.add_argument("--needed", type=int, required=True, help="train windows")
    parser.add_argument("--target-ratio", type=float, default=1.1)
    parser.add_argument("--seed", type=int, default=124)
    parser.add_argument("--chunk", type=int, default=20000, help="rows per round")
    parser.add_argument("--min-chars-per-token", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--holdout-rows", type=int, default=HOLDOUT_ROWS)
    args = parser.parse_args(argv)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from multiprocessing import get_context

    from datasets import load_from_disk

    from src.core.datasets import gpt_neox_tokenize_fn

    began = time.time()
    dataset = load_from_disk(args.data)
    if getattr(dataset, "_indices", None) is not None:
        raise ValueError("the dataset has an indices mapping; rows would not match")
    total = len(dataset)
    # Loaded before the fork: the workers share the memory-mapped table.
    _STATE["table"] = dataset.data.table
    _STATE["tokenize"] = gpt_neox_tokenize_fn()
    bounds = segment_bounds(total, holdout_rows=args.holdout_rows)
    size = args.length
    min_chars = int(math.ceil(args.min_chars_per_token * size))
    target = int(math.ceil(args.target_ratio * args.needed))
    os.makedirs(args.out, exist_ok=True)
    common = {
        "length": size,
        "data": os.path.abspath(args.data),
        "total_rows": total,
        "segments": NUM_SEGMENTS,
        "holdout_rows": args.holdout_rows,
        "seed": args.seed,
        "min_characters": min_chars,
        "code_commit": code_commit(),
        "tokenizer": "EleutherAI/gpt-neox-20b, text + <|endoftext|>",
    }
    print(f"{total} rows; segments of ~{bounds[0][2] - bounds[0][0]}", flush=True)

    with get_context("fork").Pool(args.workers) as pool:
        if not args.skip_eval:
            tasks = [
                ("eval", i, cut, end, size, min_chars, args.seed, True)
                for i, (_, cut, end) in enumerate(bounds)
            ]
            results = sorted(pool.map(scan, tasks), key=lambda r: r["segment"])
            windows = [w for r in results for w in r["windows"]]
            rows = [row for r in results for row in r["rows"]]
            np.save(os.path.join(args.out, f"long_eval_{size}.rows.npy"), rows)
            write(
                args.out,
                "long_eval",
                windows,
                size,
                {
                    **common,
                    "kind": "eval: every held-out row, the window from the start",
                    "rows_scanned": sum(r["hi"] - r["lo"] for r in results),
                    "windows": len(windows),
                    "census": census_of(
                        [r["lengths"] for r in results],
                        [r["chars"] for r in results],
                        size,
                        min_chars,
                    ),
                    "seconds": round(time.time() - began, 1),
                },
            )
            print(f"eval: {len(windows)} windows", flush=True)

        found, rounds, census_parts = [], 0, None
        scanned = [0] * NUM_SEGMENTS
        while len(found) < target:
            tasks = []
            for i, (start, cut, _) in enumerate(bounds):
                lo = start + (cut - start) // 2 + rounds * args.chunk
                hi = min(lo + args.chunk, cut)
                if lo < hi:
                    tasks.append(
                        ("train", i, lo, hi, size, min_chars, args.seed, rounds == 0)
                    )
            if not tasks:
                raise RuntimeError(
                    f"every segment's second half is scanned and only {len(found)} "
                    f"of {target} windows were found"
                )
            results = pool.map(scan, tasks)
            for r in results:
                scanned[r["segment"]] += r["hi"] - r["lo"]
                found.extend(zip(r["rows"], r["windows"]))
            if rounds == 0:
                census_parts = (
                    [r["lengths"] for r in results],
                    [r["chars"] for r in results],
                )
            rounds += 1
            print(
                f"round {rounds}: {len(found)} of {target} train windows "
                f"({time.time() - began:.0f} s)",
                flush=True,
            )

    found.sort(key=lambda pair: pair[0])
    order = np.random.default_rng(args.seed).permutation(len(found))
    windows = [found[i][1] for i in order]
    write(
        args.out,
        "long_train",
        windows,
        size,
        {
            **common,
            "kind": "train: second half of each segment's train rows, a window at "
            "a random offset per document, shuffled",
            "needed": args.needed,
            "target": target,
            "chunk": args.chunk,
            "rounds": rounds,
            "rows_scanned_per_segment": scanned,
            "rows_scanned": sum(scanned),
            "windows": len(windows),
            "census_of_the_first_round": census_of(*census_parts, size, min_chars),
            "seconds": round(time.time() - began, 1),
        },
    )
    print(f"train: {len(windows)} windows in {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
