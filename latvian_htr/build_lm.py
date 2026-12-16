"""
Builds the Latvian character language model used by lm_decode.py.

    python build_lm.py --out data/lm_char6.json
    python build_lm.py --out data/lm_char6.json --wordlist data/lv_50k.txt     # + a word frequency list
    python build_lm.py --out data/lm_written.json --no-corpus                  # ONLY the labels ("as written")

Text sources:
  * data/corpus.txt (the same text the synthetic lines are made from); left out with --no-corpus. The corpus is
    correctly spelled text, so it pulls the decoder towards correct spelling. With --no-corpus the LM learns only
    from the labels, i.e. from how the students actually write (the "exactly as written" rule);
  * the labels of the TRAINING part of --real-data. The validation part (split_real, the same --real-val-fraction
    as train.py / evaluate.py) is NOT used, otherwise the LM would know the validation sentences by heart and the
    validation CER would look better than it is. Lines listed in --exclude-dups (a csv with file_a,file_b columns,
    e.g. label-review/duplicate_lines.csv) that are duplicates of a validation line are left out too;
  * optionally --wordlist: "word count" per line (e.g. FrequencyWords lv_50k.txt). Every word is added as a
    separate short text with a weight that grows slowly with its count; this teaches the LM many word forms
    (endings with ā, ē, ī, ū, š, ž ...) that the small corpus does not have.
The ¤ strike mark is kept: it is part of the labels, so the LM learns where it usually stands.
"""
import argparse
import csv
import math
import os

from dataset import DEFAULT_REAL_VAL_FRACTION, is_real_val
from lm_decode import CharNgramLM


def read_labels(real_data: str) -> list[tuple[str, str]]:
    with open(os.path.join(real_data, "labels.csv"), encoding="utf-8", newline="") as f:
        return [(r["filename"], r["text"]) for r in csv.DictReader(f) if r.get("text")]


def read_duplicate_pairs(path: str | None) -> list[tuple[str, str]]:
    if not path:
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return [(r["file_a"], r["file_b"]) for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/lm_char6.json")
    ap.add_argument("--order", type=int, default=6, help="n of the character n-gram (6 = 5 previous characters)")
    ap.add_argument("--corpus", default="data/corpus.txt")
    ap.add_argument("--no-corpus", action="store_true", help="do not use --corpus (LM from the labels only)")
    ap.add_argument("--real-data", default="data/real_dataset")
    ap.add_argument("--real-val-fraction", type=float, default=DEFAULT_REAL_VAL_FRACTION)
    ap.add_argument("--label-weight", type=float, default=2.0,
                    help="weight of every training label line (they look most like what the model reads)")
    ap.add_argument("--exclude-dups", default=None,
                    help="csv with file_a,file_b columns: training lines that duplicate a validation line are skipped")
    ap.add_argument("--wordlist", default=None, help="'word count' per line, e.g. FrequencyWords lv_50k.txt")
    ap.add_argument("--wordlist-max", type=int, default=50000, help="use at most this many words of --wordlist")
    args = ap.parse_args()

    lm = CharNgramLM(args.order)
    n_corpus = 0
    if not args.no_corpus and os.path.exists(args.corpus):
        with open(args.corpus, encoding="utf-8") as f:
            for line in f:
                line = " ".join(line.split())
                if line:
                    lm.add_text(line)
                    n_corpus += 1

    n_labels = n_skipped = 0
    if args.real_data and os.path.exists(os.path.join(args.real_data, "labels.csv")):
        rows = read_labels(args.real_data)
        val = {fn for fn, _ in rows if is_real_val(fn, args.real_val_fraction)}
        leak = set()
        for a, b in read_duplicate_pairs(args.exclude_dups):
            if a in val:
                leak.add(b)
            if b in val:
                leak.add(a)
        for fn, text in rows:
            if fn in val or fn in leak:
                n_skipped += 1
                continue
            lm.add_text(text, args.label_weight)
            n_labels += 1

    n_words = 0
    if args.wordlist:
        with open(args.wordlist, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) != 2 or not parts[1].isdigit():
                    continue
                word, count = parts[0], int(parts[1])
                if not any(ch.isalpha() for ch in word):
                    continue
                # " word " so that the LM also learns how words start and end; weight ~ log of the frequency
                lm.add_text(" " + word + " ", weight=1.0 + math.log10(count))
                n_words += 1
                if n_words >= args.wordlist_max:
                    break

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    lm.save(args.out)
    print(f"LM order {args.order}: {n_corpus} corpus lines, {n_labels} training labels "
          f"({n_skipped} validation / duplicate lines left out), {n_words} words from the word list "
          f"-> {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
