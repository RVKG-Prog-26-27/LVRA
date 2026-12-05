"""
Measures CER / WER on the test set made by make_test_set.py, SEPARATELY for synthetic lines, for real lines
and for everything together.

    python evaluate_test_set.py --checkpoint checkpoints/crnn_best.pt
    python evaluate_test_set.py --checkpoint checkpoints/crnn_best.pt --beam-width 5 --save data/test_set/predictions.csv
    python evaluate_test_set.py --checkpoint checkpoints/crnn_best.pt --show 10

The TOTAL row is computed from all lines pooled together (sum of all edits / sum of all reference characters),
so it is NOT the average of the synthetic and the real CER: the bigger group weighs more.
The group of a line is the 'source' column of labels.csv (real / synth); without that column it is guessed
from the file name prefix (real_ / synth_).
"""
import argparse
import csv
import os
import sys

import torch

from alphabet import NUM_CLASSES, alphabet_hash, decode_beam_search, decode_greedy
from dataset import image_to_tensor, open_line_image, warn_if_preprocess_differs
from metrics import cer, edit_distance, wer
from model import load_model

BASE = os.path.dirname(os.path.abspath(__file__))


def read_test_set(folder: str) -> list[dict]:
    path = os.path.join(folder, "labels.csv")
    if not os.path.exists(path):
        sys.exit(f"Not found: {path} (make it with make_test_set.py)")
    with open(path, "rb") as f:
        if f.read(40).startswith(b"version https://git-lfs"):
            sys.exit(f"{path} is a Git LFS pointer. Run: git lfs pull")
    img_dir = os.path.join(folder, "images") if os.path.isdir(os.path.join(folder, "images")) else folder
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            fn = r["filename"]
            src = (r.get("source") or "").strip() or ("real" if fn.startswith("real_") else
                                                      "synth" if fn.startswith("synth_") else "all")
            rows.append({"file": fn, "path": os.path.join(img_dir, fn), "src": src, "ref": r["text"]})
    return rows


def predict_all(model, rows, device, beam_width: int):
    model.eval()
    with torch.no_grad():
        for k, row in enumerate(rows, 1):
            img = image_to_tensor(open_line_image(row["path"]))
            log_probs = model(img.unsqueeze(0).to(device))                  # [T, 1, C]
            row["greedy"] = decode_greedy(log_probs.argmax(dim=2).squeeze(1).tolist())
            if beam_width > 0:
                row["beam"] = decode_beam_search(log_probs.squeeze(1), beam_width=beam_width)
            if k % 500 == 0 or k == len(rows):
                print(f"  {k}/{len(rows)}", flush=True)


def report(rows, beam_width: int, show: int):
    groups = [(name, [r for r in rows if r["src"] == name]) for name in ("synth", "real")]
    others = [r for r in rows if r["src"] not in ("synth", "real")]
    if others:
        groups.append(("other", others))
    groups.append(("TOTAL", rows))
    keys = ["greedy"] + (["beam"] if beam_width > 0 else [])

    print("\n" + "=" * 78)
    head = f"{'set':<8}{'lines':>7}{'chars':>9}"
    for k in keys:
        head += f"  | {k + ' CER':>11}{k + ' WER':>11}{'exact':>8}"
    print(head)
    print("-" * len(head))
    for name, g in groups:
        if not g:
            continue
        refs = [r["ref"] for r in g]
        line = f"{name:<8}{len(g):>7}{sum(map(len, refs)):>9}"
        for k in keys:
            hyps = [r[k] for r in g]
            exact = sum(a == b for a, b in zip(refs, hyps))
            line += f"  | {cer(refs, hyps):>11.4f}{wer(refs, hyps):>11.4f}{exact:>8}"
        print(line)
        if name == "TOTAL":
            print("-" * len(head))
    print("=" * 78)

    best = "beam" if beam_width > 0 else "greedy"
    if show > 0:
        for name, g in groups[:-1]:
            worst = sorted(g, key=lambda r: edit_distance(r["ref"], r[best]), reverse=True)[:show]
            if not worst:
                continue
            print(f"\nWorst {len(worst)} lines of '{name}' ({best}):")
            for r in worst:
                print(f"  {r['file']}  edits={edit_distance(r['ref'], r[best])}\n"
                      f"    correct: {r['ref']}\n    model  : {r[best]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test-data", default=os.path.join(BASE, "data", "test_set"), help="folder made by make_test_set.py")
    ap.add_argument("--beam-width", type=int, default=0, help="also measure CTC beam search (0 = greedy only; slower)")
    ap.add_argument("--show", type=int, default=3, help="how many worst lines to print per group (0 = none)")
    ap.add_argument("--save", default=None, help="write all predictions with the CER of every line to this CSV")
    args = ap.parse_args()

    rows = read_test_set(args.test_data)
    if not rows:
        sys.exit("The test set is empty.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, NUM_CLASSES, device, alphabet_hash())
    warn_if_preprocess_differs(model.meta, args.checkpoint)

    print(f"Checkpoint: {args.checkpoint}\nTest set: {args.test_data} ({len(rows)} lines), device: {device}")
    predict_all(model, rows, device, args.beam_width)
    report(rows, args.beam_width, args.show)

    if args.save:
        best = "beam" if args.beam_width > 0 else "greedy"
        with open(args.save, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["filename", "source", "reference", "prediction", "edits", "line_cer"])
            for r in rows:
                e = edit_distance(r["ref"], r[best])
                w.writerow([r["file"], r["src"], r["ref"], r[best], e, f"{e / max(len(r['ref']), 1):.4f}"])
        print(f"\nPredictions saved to {args.save}")


if __name__ == "__main__":
    main()
