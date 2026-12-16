"""
Lists the lines where the model and the label disagree ONLY about a diacritic (ā/a, š/s, ļ/l, ē/e ...).

    python diacritic_mismatches.py reports/crnn_best_20261212_194036/samples_real_all.csv
    python diacritic_mismatches.py reports/<report>/samples_real_all.csv --out reports/<report>/diacritic_check.csv

Why: a visual check of 32 such cases (2026-12-16) showed that about 3 of 4 were LABEL mistakes, not model
mistakes: the label "corrects" the spelling (tās, vēstures, sākās) although the writer wrote no mark, or leaves a
mark out that the writer did write (rodās, Literārā). Every such line teaches the network the wrong thing and
counts as a model error in the report. Fix the labels first (with verity_labels.py), then retrain and measure.

The output csv has one row per mismatching character, sorted by file name:
  filename, word_label, word_model, label_char, model_char, label, model
Look at the picture and keep whichever spelling matches what is WRITTEN on the paper.
"""
import argparse
import csv
import difflib
import os
import unicodedata
from collections import Counter


def base_letter(c: str) -> str:
    """ā -> a, Š -> S, ļ -> l (the letter without its diacritic)."""
    return unicodedata.normalize("NFD", c)[0]


def word_at(text: str, pos: int) -> str:
    start = text.rfind(" ", 0, pos) + 1
    end = text.find(" ", pos)
    return text[start:] if end < 0 else text[start:end]


def diacritic_diffs(label: str, model: str) -> list[tuple[int, int]]:
    """Positions (in label, in model) of single characters that differ only by a diacritic."""
    out = []
    sm = difflib.SequenceMatcher(None, label, model, autojunk=False)
    for op, a1, a2, b1, b2 in sm.get_opcodes():
        if op == "replace" and a2 - a1 == b2 - b1:
            for k in range(a2 - a1):
                x, y = label[a1 + k], model[b1 + k]
                if x != y and base_letter(x) == base_letter(y):
                    out.append((a1 + k, b1 + k))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("samples", help="samples_*.csv of an evaluate.py report (columns filename, correct, greedy)")
    ap.add_argument("--column", default="greedy", help="which model column to compare (greedy or beam)")
    ap.add_argument("--out", default=None, help="output csv (default: diacritic_check.csv next to the input)")
    args = ap.parse_args()

    out_path = args.out or os.path.join(os.path.dirname(os.path.abspath(args.samples)), "diacritic_check.csv")
    rows_out, pairs, lines = [], Counter(), set()
    with open(args.samples, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            label, model = r["correct"], r[args.column]
            for i, j in diacritic_diffs(label, model):
                pairs[(label[i], model[j])] += 1
                lines.add(r["filename"])
                rows_out.append({"filename": r["filename"], "word_label": word_at(label, i),
                                 "word_model": word_at(model, j), "label_char": label[i], "model_char": model[j],
                                 "label": label, "model": model})
    rows_out.sort(key=lambda r: r["filename"])
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "word_label", "word_model", "label_char", "model_char",
                                          "label", "model"])
        w.writeheader()
        w.writerows(rows_out)
    print(f"{len(rows_out)} diacritic-only differences on {len(lines)} lines -> {out_path}")
    print("most common (label -> model):", ", ".join(f"{a}->{b} {n}" for (a, b), n in pairs.most_common(10)))


if __name__ == "__main__":
    main()
