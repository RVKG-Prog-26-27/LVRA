"""
Stage-0 check of data/real_dataset/labels.csv BEFORE training. Run from latvian_htr/:

    python check_labels.py                       # labels + images checks
    python check_labels.py --ctc                 # also: is T (CTC steps) enough for every text?
    python check_labels.py --data some/folder --report my_report.csv

What it checks:
  1. characters that are NOT in alphabet.py (LineFolderDataset silently drops such lines!) + character frequencies
  2. the strike mark: a struck word WITHOUT a correction is written as a separate token "¤";
     a struck word WITH a correction above it is written as the correction (no mark).
     Text alone cannot show a forgotten "¤" (needs the image), but it can find a malformed mark:
     glued to a word ("¤word", "word¤"), several marks glued together ("¤¤") ...
  3. empty texts, leading/trailing/double spaces, line breaks inside a text
  4. csv rows without an image file, image files without a csv row, duplicate file names
  5. (--ctc) lines whose text is too long for the network: T = W//2 (x_stride 2) or W//4 (x_stride 4)
     must be >= len(text) + number of neighbouring equal letters (CTC needs a blank between them)

Exit code 1 if there are blocking problems (unknown characters, missing images, glued marks, duplicates).
Only the standard library, Pillow and alphabet.py (no PyTorch) are needed.
"""
import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

from alphabet import ALPHABET, CHAR_TO_IDX, STRIKE_MARK

TARGET_HEIGHT = 64
RARE = 5   # a character seen fewer times than this is listed as "rare"


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        head = f.read(200)
        if head.startswith("version https://git-lfs"):
            sys.exit(f"{path} is only a Git LFS pointer. Run 'git lfs pull' first.")
        f.seek(0)
        reader = csv.DictReader(f)
        if not reader.fieldnames or "filename" not in reader.fieldnames or "text" not in reader.fieldnames:
            sys.exit("labels.csv must have the columns filename,text")
        return [(r["filename"], r["text"] or "") for r in reader]


def show(title, items, limit=15):
    print(f"\n{title}: {len(items)}")
    for it in items[:limit]:
        print("   ", it)
    if len(items) > limit:
        print(f"    ... and {len(items) - limit} more (see the report file)")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")   # a Windows console may not know every character
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join("data", "real_dataset"))
    ap.add_argument("--ctc", action="store_true", help="also check that the text fits into T steps of the CTC")
    ap.add_argument("--report", default="labels_check_report.csv", help="every problem, one row per problem")
    args = ap.parse_args()

    labels_path = os.path.join(args.data, "labels.csv")
    if not os.path.exists(labels_path):
        sys.exit(f"File not found: {labels_path}")
    rows = read_rows(labels_path)
    img_dir = os.path.join(args.data, "images")
    if not os.path.isdir(img_dir):
        img_dir = args.data
    print(f"{labels_path}: {len(rows)} rows; alphabet: {len(ALPHABET)} classes (with blank)")

    problems = []          # (kind, filename, detail)
    blocking = set()

    # 1. alphabet
    freq = Counter()
    unknown = defaultdict(list)
    for fn, text in rows:
        freq.update(text)
        for ch in set(text):
            if ch not in CHAR_TO_IDX:
                unknown[ch].append(fn)
    if unknown:
        blocking.add("unknown_char")
        print("\nCharacters NOT in alphabet.py (these lines are skipped in training):")
        for ch, files in sorted(unknown.items(), key=lambda kv: -len(kv[1])):
            print(f"    {ch!r} U+{ord(ch):04X}: {len(files)} lines, e.g. {', '.join(files[:3])}")
            for fn in files:
                problems.append(("unknown_char", fn, f"{ch!r} U+{ord(ch):04X}"))
    else:
        print("\nAlphabet: all characters are known.")

    total = sum(freq.values())
    print(f"\nCharacters in total: {total}; different: {len(freq)}")
    rare = sorted((c for c in ALPHABET[1:] if 0 < freq[c] < RARE), key=lambda c: freq[c])
    unseen = [c for c in ALPHABET[1:] if freq[c] == 0]
    print(f"Strike mark {STRIKE_MARK!r} seen {freq[STRIKE_MARK]} times")
    print(f"Rare (<{RARE}) alphabet characters: {''.join(rare) or '-'}")
    print(f"Alphabet characters never seen ({len(unseen)}): {''.join(unseen) or '-'}")
    print("Most frequent: " + "  ".join(f"{c!r}:{n}" for c, n in freq.most_common(12)))

    # 2. strike mark format
    marked_lines = 0
    for fn, text in rows:
        if STRIKE_MARK not in text:
            continue
        marked_lines += 1
        for tok in text.split():
            if STRIKE_MARK in tok and tok != STRIKE_MARK:
                blocking.add("glued_mark")
                problems.append(("glued_mark", fn, f"token {tok!r}: the mark must be a separate word"))
    print(f"\nLines with the strike mark: {marked_lines} ({marked_lines / max(len(rows), 1):.1%})")
    print("(A forgotten mark for a struck word WITHOUT a correction cannot be found from the text: "
          "check those lines on the images, e.g. in verity_labels.py.)")

    # 3. text hygiene
    for fn, text in rows:
        if not text.strip():
            problems.append(("empty_text", fn, ""))
        elif text != text.strip():
            problems.append(("edge_space", fn, repr(text[:1] + "..." + text[-1:])))
        if "  " in text:
            problems.append(("double_space", fn, ""))
        if "\n" in text or "\r" in text:
            problems.append(("line_break", fn, ""))

    # 4. files
    seen, dup = set(), []
    for fn, _ in rows:
        if fn in seen:
            dup.append(fn)
        seen.add(fn)
    for fn in dup:
        blocking.add("duplicate")
        problems.append(("duplicate", fn, "listed more than once"))
    missing = [fn for fn, _ in rows if not os.path.exists(os.path.join(img_dir, fn))]
    for fn in missing:
        blocking.add("missing_image")
        problems.append(("missing_image", fn, "no such file in " + img_dir))
    on_disk = {f for f in os.listdir(img_dir) if os.path.isfile(os.path.join(img_dir, f)) and not f.startswith(".")
               and f.lower().endswith((".png", ".jpg", ".jpeg"))}
    orphans = sorted(on_disk - seen)
    for fn in orphans:
        problems.append(("orphan_image", fn, "not in labels.csv"))

    # 5. CTC length
    if args.ctc:
        from PIL import Image
        bad2, bad4, worst = 0, 0, []
        checked = 0
        for fn, text in rows:
            p = os.path.join(img_dir, fn)
            if not os.path.exists(p) or not text:
                continue
            try:
                with Image.open(p) as im:
                    w, h = im.size
            except Exception:
                problems.append(("unreadable_image", fn, ""))
                continue
            checked += 1
            w64 = max(1, int(w * (TARGET_HEIGHT / h)))
            need = len(text) + sum(a == b for a, b in zip(text, text[1:]))
            t2, t4 = max(w64 // 2, 1), max(w64 // 4, 1)
            bad2 += t2 < need
            bad4 += t4 < need
            if t4 < need:
                problems.append(("ctc_too_short_x4", fn, f"T={t4}, needed>={need}"))
            if t2 < need:
                problems.append(("ctc_too_short_x2", fn, f"T={t2}, needed>={need}"))
            worst.append((t4 / need, fn, t4, need))
        worst.sort()
        print(f"\nCTC check on {checked} images: too short for x_stride 2: {bad2}, for x_stride 4: {bad4}")
        for ratio, fn, t4, need in worst[:8]:
            print(f"    {fn}: T(x4)={t4}, needed>={need}, ratio {ratio:.2f}")
        if bad4 and not bad2:
            print("    -> x_stride 4 loses some lines, x_stride 2 does not: consider --x-stride 2")

    # summary
    kinds = Counter(k for k, _, _ in problems)
    print("\n=== Summary ===")
    if not kinds:
        print("No problems found.")
    for k, n in sorted(kinds.items()):
        print(f"  {k}: {n}{'   <-- blocking' if k in blocking else ''}")
    show("Missing images", missing)
    show("Orphan images (no row in labels.csv)", orphans)
    with open(args.report, "w", encoding="utf-8", newline="") as f:   # always: an old report must not stay behind
        w = csv.writer(f)
        w.writerow(["problem", "filename", "detail"])
        w.writerows(problems)
    print(f"\nAll problems ({len(problems)}): {args.report}")
    sys.exit(1 if blocking else 0)


if __name__ == "__main__":
    main()
