"""
Closes the holes in the numbering of a data set (0001.png, 0002.png, ...) after lines were deleted in
verity_labels.py. Run it ONCE, by ONE person, when everybody else has pushed their work and will pull
right after you push. Run in latvian_htr/:

    python renumber_files.py                 # only shows what would be renamed, changes nothing
    python renumber_files.py --yes           # does it
    python renumber_files.py --data data/real_dataset --yes

Why it is a separate step: renaming files changes the file name in almost every row of labels.csv. If somebody
else edits labels.csv at the same time, their rows land on the wrong images after pull / merge. verity_labels.py
therefore never renames files on delete; the counter at the top ("line 41 / 5676") has no holes anyway.

What it does:
  * rows with a plain number as name (0042.png) get the numbers 1, 2, 3 ... in their current order,
    with the same number of digits; images/ and images/_originals/ are renamed to match;
  * names that are not plain numbers (real_0042.png, batch_0001.png) are left alone;
  * labels.csv is rewritten (backup labels.<time>.csv.bak first), other columns are kept;
  * renumber_<time>.csv (old_name,new_name) is written next to labels.csv, so older edits or reports can
    be mapped to the new names.
Safety checks (skip with --force): no uncommitted changes in the data folder, and the branch is not behind
its remote (it runs git fetch first).
After it: commit + push at once, tell everybody to pull, and re-run check_labels.py (old reports use old names).
Note: dataset.is_real_val splits by blocks of 50 numbers, so a few lines near block edges change between the
train and validation part.
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent


def read_labels(path: Path):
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
    n_extra = max(len(header) - 2, 0)
    for r in data[1:]:
        if not r:
            continue
        r = r + [""] * (2 + n_extra - len(r))
        if n_extra:
            rows.append([r[0], ",".join(r[1:len(r) - n_extra])] + r[len(r) - n_extra:])
        else:
            rows.append([r[0], ",".join(r[1:])])     # unquoted commas inside the text are joined back
    return header, rows


def git(args, cwd):
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)


def git_checks(folder: Path):
    if git(["rev-parse", "--show-toplevel"], folder).returncode != 0:
        print("(not a git repository: git checks skipped)")
        return
    dirty = git(["status", "--porcelain", "--", "."], folder).stdout.strip()
    if dirty:
        sys.exit("There are uncommitted changes in the data folder. Commit + push them first (or --force):\n" +
                 "\n".join(dirty.splitlines()[:10]))
    print("git fetch ...")
    if git(["fetch"], folder).returncode != 0:
        sys.exit("git fetch failed: cannot check that you have everybody's work (use --force to skip)")
    behind = git(["rev-list", "--count", "HEAD..@{u}"], folder)
    if behind.returncode == 0 and behind.stdout.strip() not in ("", "0"):
        sys.exit(f"Your branch is {behind.stdout.strip()} commit(s) behind the remote. Pull first (or --force).")


def main():
    ap = argparse.ArgumentParser(description="Renumber 0001.png ... without holes (run once, coordinated).")
    ap.add_argument("--data", default=str(BASE / "data" / "real_dataset"), help="folder with labels.csv (+ images/)")
    ap.add_argument("--yes", action="store_true", help="really rename (without it: only show the plan)")
    ap.add_argument("--force", action="store_true", help="skip the git checks")
    args = ap.parse_args()

    folder = Path(args.data).resolve()
    csv_path = folder / "labels.csv"
    if not csv_path.exists():
        sys.exit(f"Not found: {csv_path}")
    img_dir = folder / "images" if (folder / "images").is_dir() else folder
    orig_dir = img_dir / "_originals"
    header, rows = read_labels(csv_path)

    numbered = [r for r in rows if os.path.splitext(r[0])[0].isdigit()]
    if len({r[0] for r in numbered}) != len(numbered):
        sys.exit("labels.csv has duplicate file names: fix them first (check_labels.py shows them)")
    width = max((len(os.path.splitext(r[0])[0]) for r in numbered), default=4)
    moves = {}
    for i, r in enumerate(sorted(numbered, key=lambda r: int(os.path.splitext(r[0])[0])), start=1):
        new = f"{i:0{width}d}{os.path.splitext(r[0])[1]}"
        if new != r[0]:
            moves[r[0]] = new
    if not moves:
        print("The numbering has no holes, nothing to do.")
        return
    first = min(moves, key=lambda f: int(os.path.splitext(f)[0]))
    print(f"{csv_path}: {len(rows)} rows, {len(moves)} files get a new name (first: {first} -> {moves[first]})")

    # a target name that belongs to a file which is not renamed itself (an image without a row) would be overwritten
    for d in (img_dir, orig_dir):
        if d.is_dir():
            on_disk = {p.name for p in d.iterdir() if p.is_file()}
            clash = sorted(n for n in set(moves.values()) & on_disk if n not in moves)
            if clash:
                sys.exit(f"{d} has files without a row in labels.csv that would be overwritten: {clash[:10]}\n"
                         "Move or delete them first (check_labels.py lists them as orphan images).")
    if not args.yes:
        print("Nothing changed. Run again with --yes to rename.")
        return
    if not args.force:
        git_checks(folder)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    shutil.copy2(csv_path, csv_path.with_name(f"labels.{stamp}.csv.bak"))
    with open(folder / f"renumber_{stamp}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["old_name", "new_name"])
        w.writerows(sorted(moves.items(), key=lambda m: int(os.path.splitext(m[0])[0])))

    # new number <= old number for every file, so ascending order never overwrites a file still to be moved
    order = sorted(moves, key=lambda f: int(os.path.splitext(f)[0]))
    for d in (img_dir, orig_dir):
        if not d.is_dir():
            continue
        for old in order:
            if (d / old).is_file():
                os.rename(d / old, d / moves[old])
    for r in rows:
        r[0] = moves.get(r[0], r[0])
    tmp = csv_path.with_name("labels.csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, csv_path)
    print(f"Done: {len(moves)} files renamed, map in renumber_{stamp}.csv.")
    print("Now: commit + push at once, tell everybody to pull, re-run check_labels.py.")


if __name__ == "__main__":
    main()
