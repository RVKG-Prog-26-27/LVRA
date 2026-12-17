"""
Look-alike letter confusions in an evaluation report, and hard-line weights for training.

The model mixes up cursive letters that look alike (a<->o, n<->r, u->a, a->e, z->r, k->n, m->n, d->t). This script
reads a samples_<set>.csv written by evaluate.py (filename, correct, greedy, ...), aligns every model answer with
the correct text and counts these substitutions.

1) Measure (compare two models on the SAME lines):
    python confusions.py reports/crnn_best_20261212_194036/samples_real_all.csv
    python confusions.py reports/<old>/samples_real_all.csv reports/<new>/samples_real_all.csv
   The counts are shown separately for the training and the validation part of the real data (the same split as
   train.py). Only the validation part tells how the model does on lines it has not learned by heart.
   --exclude-dups data/duplicate_lines.csv leaves out validation lines that have a near-duplicate in the
   training part (pages that were segmented twice), so the validation numbers are honest.

2) Make weights for train.py --real-weights (hard example mining):
    python confusions.py reports/crnn_best_20261212_194036/samples_real_all.csv --weights-out data/real_weights.csv
   Every real line gets weight 1 + (number of look-alike confusions in it), at most --max-weight. Lines with a very
   high CER (> --max-cer) keep weight 1: there the label or the crop is usually wrong, and repeating a wrong label
   would only teach the error. train.py repeats a line with weight 3 three times as often as a normal line, so the
   network sees the difficult a/o, n/r ... shapes more often (the share of real lines stays --real-share).
"""
import argparse
import csv
import os
from collections import Counter

# (correct letter, model letter): the look-alike cursive pairs from the evaluation of 2026-12-12
DEFAULT_PAIRS = "ao,oa,nr,rn,ua,ae,zr,kn,mn,dt"


def substitutions(ref: str, hyp: str) -> list[tuple[str, str]]:
    """The (correct, model) character pairs that a minimal edit alignment of ref -> hyp substitutes."""
    n, m = len(ref), len(hyp)
    d = [list(range(m + 1))] + [[i] + [0] * m for i in range(1, n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, out = n, m, []
    while i > 0 and j > 0:
        if d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                out.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def parse_pairs(text: str) -> set[tuple[str, str]]:
    pairs = set()
    for p in text.split(","):
        p = p.strip()
        if len(p) != 2:
            raise SystemExit(f"--pairs: '{p}' must be two letters (correct, model), e.g. ao")
        pairs.add((p[0], p[1]))
    return pairs


def read_samples(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and "greedy" not in rows[0]:
        raise SystemExit(f"{path}: no 'greedy' column; give a samples_<set>.csv written by evaluate.py")
    return rows


def line_confusions(row: dict, pairs: set) -> list[tuple[str, str]]:
    """Look-alike confusions of one line, case ignored (A->o counts as a->o)."""
    return [(a.lower(), b.lower()) for a, b in substitutions(row["correct"], row["greedy"])
            if (a.lower(), b.lower()) in pairs]


def dup_val_files(path: str, fraction: float) -> set[str]:
    """Validation files that have a near-duplicate in the training part (duplicate_lines.csv: file_a, file_b)."""
    from dataset import is_real_val
    out = set()
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            a, b = r["file_a"], r["file_b"]
            va, vb = is_real_val(a, fraction), is_real_val(b, fraction)
            if va and not vb:
                out.add(a)
            elif vb and not va:
                out.add(b)
    return out


def summarize(path: str, pairs: set, fraction: float, exclude: set[str]) -> dict:
    from dataset import is_real_val
    stats = {part: {"lines": 0, "chars": 0, "pairs": Counter()} for part in ("train", "val")}
    for row in read_samples(path):
        if row["filename"] in exclude:
            continue
        part = "val" if is_real_val(row["filename"], fraction) else "train"
        s = stats[part]
        s["lines"] += 1
        s["chars"] += len(row["correct"])
        s["pairs"].update(line_confusions(row, pairs))
    return stats


def print_table(paths: list[str], pairs: set, fraction: float, exclude: set[str]):
    all_stats = [summarize(p, pairs, fraction, exclude) for p in paths]
    order = sorted(pairs, key=lambda p: -sum(st[part]["pairs"][p] for st in all_stats for part in ("train", "val")))
    names = [os.path.basename(os.path.dirname(os.path.abspath(p))) or p for p in paths]
    for part in ("train", "val"):
        lines = all_stats[0][part]["lines"]
        print(f"\n=== {part}: {lines} lines" + (f" (without {len(exclude)} near-duplicates of training lines)"
                                                 if part == "val" and exclude else "") + " ===")
        print(f"{'pair':<8}" + "".join(f"{n[-28:]:>30}" for n in names))
        for a, b in order:
            print(f"{a + '->' + b:<8}" + "".join(f"{st[part]['pairs'][(a, b)]:>30}" for st in all_stats))
        totals = [sum(st[part]["pairs"].values()) for st in all_stats]
        print(f"{'total':<8}" + "".join(f"{t:>30}" for t in totals))
        per = [1000 * t / max(1, st[part]["chars"]) for t, st in zip(totals, all_stats)]
        print(f"{'per 1k':<8}" + "".join(f"{p:>30.2f}" for p in per) + "   (confusions per 1000 characters)")
        if any(st[part]["lines"] != lines for st in all_stats):
            print("WARNING: the reports cover different lines; compare 'per 1k', not the counts")


def write_weights(path: str, out: str, pairs: set, max_weight: int, max_cer: float):
    rows = read_samples(path)
    hist = Counter()
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "weight", "confusions"])
        for row in rows:
            conf = line_confusions(row, pairs)
            cer = float(row.get("cer_greedy") or 0)
            weight = 1 if cer > max_cer else min(max_weight, 1 + len(conf))
            hist[weight] += 1
            w.writerow([row["filename"], weight, " ".join(a + ">" + b for a, b in conf)])
    print(f"Weights written to {out}: " + ", ".join(f"{hist[k]} lines x{k}" for k in sorted(hist)))


def main():
    from dataset import DEFAULT_REAL_VAL_FRACTION
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("samples", nargs="+", help="samples_<set>.csv file(s) from evaluate.py")
    ap.add_argument("--pairs", default=DEFAULT_PAIRS, help=f"look-alike pairs 'correct model' (default {DEFAULT_PAIRS})")
    ap.add_argument("--real-val-fraction", type=float, default=DEFAULT_REAL_VAL_FRACTION)
    ap.add_argument("--exclude-dups", default=None, help="duplicate_lines.csv: skip val lines duplicated in train")
    ap.add_argument("--weights-out", default=None, help="write train.py --real-weights file from the FIRST report")
    ap.add_argument("--max-weight", type=int, default=4)
    ap.add_argument("--max-cer", type=float, default=0.3, help="lines with a higher CER keep weight 1")
    args = ap.parse_args()
    pairs = parse_pairs(args.pairs)
    exclude = dup_val_files(args.exclude_dups, args.real_val_fraction) if args.exclude_dups else set()
    print_table(args.samples, pairs, args.real_val_fraction, exclude)
    if args.weights_out:
        write_weights(args.samples[0], args.weights_out, pairs, args.max_weight, args.max_cer)


if __name__ == "__main__":
    main()
