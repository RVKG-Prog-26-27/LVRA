"""
Takes random lines out of the synthetic and the real data sets and puts them into a separate TEST folder.
The chosen lines are REMOVED from the source data sets (images + rows of labels.csv), so they can never
get into training. Use the test folder only for the final measurement after training.

Result:
    <out>/images/...      real_0042.png, synth_synth_30k_000017.png, ...
    <out>/labels.csv      filename,text,source        (source = real / synth; the format LineFolderDataset reads)
    <out>/manifest.json   seed, parameters, original names (for traceability)

Examples (run in latvian_htr/):
    # 1000 lines, 70% synthetic + 30% real
    python make_test_set.py --total 1000 --synth-percent 70 --synth-data data/synth_30k

    # only look at what would happen, change nothing
    python make_test_set.py --total 500 --synth-percent 50 --synth-data data/synth_30k --dry-run

    # real lines chosen one by one instead of whole blocks of 50
    python make_test_set.py --total 300 --synth-percent 0 --real-group-size 1

Measure afterwards (evaluate.py reads the folder like a real data set):
    python evaluate.py --checkpoint checkpoints/crnn_best.pt --real-data data/test_set --real-split all --real-val-fraction 0

IMPORTANT
  * Close verity_labels.py before running: it keeps labels.csv in memory and would write the removed rows back.
  * Safe order: files are copied first, then labels.csv is rewritten (a backup labels.<time>.csv.bak is made),
    and only then the originals are deleted.
  * After removing lines from a synthetic set its pack (<set>/packed/) is outdated: train.py will say so,
    re-pack with `python packed_lines.py <set>`.
"""
import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

from alphabet import CHAR_TO_IDX

BASE = Path(__file__).resolve().parent
REAL_SPLIT_BLOCK = 50   # same block size as dataset.REAL_SPLIT_BLOCK


# ------------------------------------------------------------------ reading

def read_csv(path: Path):
    """Returns (header, rows). Every row has at least 2 cells; unquoted commas inside the text are joined back."""
    with open(path, "rb") as f:
        if f.read(40).startswith(b"version https://git-lfs"):
            sys.exit(f"{path} is a Git LFS pointer, not the real file. Run: git lfs pull")
    for enc in ("utf-8-sig", "cp1257"):
        try:
            with open(path, newline="", encoding=enc) as f:
                data = list(csv.reader(f))
            break
        except UnicodeDecodeError:
            continue
    else:
        sys.exit(f"Could not read {path}")
    if not data or [c.strip() for c in data[0][:2]] != ["filename", "text"]:
        sys.exit(f"{path}: the header must start with 'filename,text'")
    header, rows = data[0], []
    for r in data[1:]:
        if not r:
            continue
        if len(header) == 2 and len(r) > 2:
            r = [r[0], ",".join(r[1:])]
        rows.append(r)
    return header, rows


def load_pool(folder: str, kind: str) -> dict:
    folder = Path(folder)
    csv_path = folder / "labels.csv"
    if not csv_path.exists():
        sys.exit(f"Not found: {csv_path}")
    header, rows = read_csv(csv_path)
    img_dir = folder / "images" if (folder / "images").is_dir() else folder
    items, skipped = [], {"no image file": 0, "empty text": 0, "characters not in alphabet": 0, "bad row": 0}
    for i, r in enumerate(rows):
        if len(r) < 2:
            skipped["bad row"] += 1
        elif not (img_dir / r[0]).is_file():
            skipped["no image file"] += 1
        elif not r[1].strip():
            skipped["empty text"] += 1
        elif any(c not in CHAR_TO_IDX for c in r[1]):
            skipped["characters not in alphabet"] += 1
        else:
            items.append((i, r[0], r[1]))
    bad = {k: v for k, v in skipped.items() if v}
    print(f"[{kind}] {folder}: {len(items)} usable lines of {len(rows)}" + (f" (skipped: {bad})" if bad else ""))
    return {"kind": kind, "folder": folder, "csv": csv_path, "header": header, "rows": rows,
            "img_dir": img_dir, "items": items, "removed": set()}


# ------------------------------------------------------------------ selection

def group_key(fn: str, size: int):
    """Lines that probably come from one page / one writer share a key (as in dataset.is_real_val)."""
    stem = os.path.splitext(fn)[0]
    if stem.isdigit():
        return ("block", int(stem) // size)
    m = re.match(r"^(.*)_\d+$", stem)          # files saved by the web server: <batch>_0001.png
    return ("batch", m.group(1)) if m else ("single", stem)


def pick_real(items, n: int, group_size: int, rng: random.Random):
    """n real lines. group_size > 1: whole groups (blocks) of neighbouring lines are taken, so the test lines
    do not share a page / writer with training lines. Only the last, missing few lines come from one more group."""
    if group_size <= 1:
        return rng.sample(items, n)
    groups = {}
    for it in items:
        groups.setdefault(group_key(it[1], group_size), []).append(it)
    keys = list(groups)
    rng.shuffle(keys)
    chosen, left, unused = [], n, []
    for k in keys:
        if len(groups[k]) <= left:
            chosen += groups[k]
            left -= len(groups[k])
        else:
            unused.append(k)
        if left == 0:
            break
    if left > 0 and unused:
        chosen += rng.sample(groups[unused[0]], min(left, len(groups[unused[0]])))
    return chosen


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--total", type=int, required=True, help="how many lines the test set will have")
    ap.add_argument("--synth-percent", type=float, default=50.0,
                    help="share of synthetic lines in %% (0..100); the rest is real (default 50)")
    ap.add_argument("--synth-data", nargs="*", default=[], help="one or more synthetic folders (labels.csv + images/)")
    ap.add_argument("--real-data", default=str(BASE / "data" / "real_dataset"), help="real data folder")
    ap.add_argument("--out", default=str(BASE / "data" / "test_set"), help="output test folder")
    ap.add_argument("--real-group-size", type=int, default=REAL_SPLIT_BLOCK,
                    help=f"real lines are taken in blocks of this many consecutive numbers (default {REAL_SPLIT_BLOCK}); "
                         "1 = pick every line separately")
    ap.add_argument("--seed", type=int, default=None, help="random seed (default: random, it is printed)")
    ap.add_argument("--dry-run", action="store_true", help="only show the plan, change nothing")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    args = ap.parse_args()

    if args.total < 1:
        ap.error("--total must be >= 1")
    if not 0 <= args.synth_percent <= 100:
        ap.error("--synth-percent must be between 0 and 100")
    n_synth = round(args.total * args.synth_percent / 100)
    n_real = args.total - n_synth
    if n_synth > 0 and not args.synth_data:
        ap.error("--synth-data is needed when --synth-percent > 0")

    out = Path(args.out)
    if (out / "labels.csv").exists():
        sys.exit(f"{out} already has a labels.csv. Choose another --out (or remove the old test set on purpose).")

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**31)
    rng = random.Random(seed)
    print(f"Seed: {seed}")

    synth_pools = [load_pool(f, "synth") for f in args.synth_data] if n_synth else []
    real_pool = load_pool(args.real_data, "real") if n_real else None

    synth_items = [(p, it) for p in synth_pools for it in p["items"]]
    if n_synth > len(synth_items):
        print(f"WARNING: only {len(synth_items)} synthetic lines available, asked for {n_synth}")
        n_synth = len(synth_items)
    if real_pool and n_real > len(real_pool["items"]):
        print(f"WARNING: only {len(real_pool['items'])} real lines available, asked for {n_real}")
        n_real = len(real_pool["items"])
    if n_synth + n_real == 0:
        sys.exit("Nothing to select.")

    chosen = rng.sample(synth_items, n_synth) if n_synth else []
    if n_real:
        chosen += [(real_pool, it) for it in pick_real(real_pool["items"], n_real, args.real_group_size, rng)]

    print(f"\nTest set: {n_synth + n_real} lines = {n_synth} synthetic + {n_real} real  ->  {out}")
    for p in synth_pools + ([real_pool] if real_pool else []):
        taken = sum(1 for q, _ in chosen if q is p)
        print(f"  {p['folder']}: {taken} will be removed, {len(p['rows']) - taken} rows remain")
    if args.dry_run:
        print("Dry run: nothing was changed.")
        return
    if not args.yes and input("Move these lines out of the source data sets? [y/N] ").strip().lower() != "y":
        sys.exit("Cancelled.")

    # 1) copy the images and write the test labels (originals are still untouched)
    (out / "images").mkdir(parents=True, exist_ok=True)
    test_rows, manifest_items, used = [], [], set()
    for p, (row_idx, fn, text) in chosen:
        prefix = "real_" if p["kind"] == "real" else f"synth_{p['folder'].name}_"
        new = prefix + fn
        if new in used:
            sys.exit(f"Name collision: {new}")
        used.add(new)
        shutil.copy2(p["img_dir"] / fn, out / "images" / new)
        orig = p["img_dir"] / "_originals" / fn           # backup made by verity_labels.py after cropping
        if orig.is_file():
            (out / "_originals").mkdir(exist_ok=True)
            shutil.copy2(orig, out / "_originals" / new)
        test_rows.append([new, text, p["kind"]])
        manifest_items.append({"file": new, "source_folder": str(p["folder"]), "source_file": fn})
        p["removed"].add(row_idx)
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["filename", "text", "source"])
        w.writerows(test_rows)
    with open(out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": seed, "total": len(test_rows),
                   "synthetic": n_synth, "real": n_real, "real_group_size": args.real_group_size,
                   "items": manifest_items}, f, ensure_ascii=False, indent=1)

    # 2) remove the chosen rows from the source labels.csv (backup first), 3) delete the original images
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for p in synth_pools + ([real_pool] if real_pool else []):
        if not p["removed"]:
            continue
        backup = p["csv"].with_name(f"labels.{stamp}.csv.bak")
        shutil.copy2(p["csv"], backup)
        tmp = p["csv"].with_name("labels.csv.tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(p["header"])
            w.writerows(r for i, r in enumerate(p["rows"]) if i not in p["removed"])
        os.replace(tmp, p["csv"])
        for i in p["removed"]:
            fn = p["rows"][i][0]
            (p["img_dir"] / fn).unlink(missing_ok=True)
            (p["img_dir"] / "_originals" / fn).unlink(missing_ok=True)
        print(f"{p['folder']}: removed {len(p['removed'])} rows, backup: {backup.name}")
        if p["kind"] == "synth" and (p["folder"] / "packed").is_dir():
            print(f"  its pack is outdated -> python packed_lines.py {p['folder']}")

    print(f"\nDone: {len(test_rows)} lines in {out}")


if __name__ == "__main__":
    main()
