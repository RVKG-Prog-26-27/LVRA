"""
Evaluation: CER (Character Error Rate) and WER (Word Error Rate), see metrics.py. CER 0.05 = 5% wrong characters.

How to run:
    python evaluate.py --checkpoint checkpoints/crnn_best.pt
    python evaluate.py --checkpoint checkpoints/crnn_best.pt --real-data data/real_dataset --synthetic 300
    python evaluate.py --checkpoint checkpoints/crnn_best.pt --beam-width 5      # also CTC beam search (slow)
    python evaluate.py --checkpoint checkpoints/crnn_best.pt --lm data/lm_char6.json   # beam search + Latvian LM
    python evaluate.py --checkpoint checkpoints/crnn_best.pt --worst 30          # 30 worst lines per set
    python evaluate.py --checkpoint checkpoints/crnn_best.pt --report-dir reports/my_run
    python evaluate.py --checkpoint checkpoints/crnn_best.pt --no-report         # console only

Real lines: by default only the part held out from training is used (--real-split val; the same split as in
train.py, controlled by --real-val-fraction), because that is the only honest measurement. Use
--real-split all to measure on everything (the training part is then "known" to the model and the result is
too optimistic).

Worst examples: after the metrics, the --worst lines with the highest CER (or the most edits, --worst-by edits)
are printed with the correct text and what the model read. The best decoding is used for the ranking: beam
search if --beam-width > 0, otherwise greedy.

Report (written by default to reports/<checkpoint>_<date_time>/, change with --report-dir):
    summary.txt            everything that was printed to the console
    summary.json           the numbers (CER, WER, exact matches per set and decoding) + settings
    samples_<set>.csv      EVERY evaluated line: filename, correct text, model text(s), edits, CER, exact
    worst_<set>.txt        the worst lines, with correct / model text
    bad_<set>.csv          ALL lines with at least one error, worst first: rank,filename,cer,edits,correct,model.
                           Open it in the labelling tool to go through every bad line (see below)
    worst_<set>_p01.png    pictures of the --worst lines (original, what the network sees after the black-and-white
    worst_<set>_p02.png    conversion, correct text, model text), 30 lines per picture, so the files stay small
<set> is "real_val" / "real_train" / "real_all" and "synthetic".

Going through the bad lines in the labelling tool (original + black-and-white version shown one under the other,
the model's guess in the status field, Enter = next bad line, edits / crop / delete work on the real data):
    python verity_labels.py --worst reports/<run>/bad_real_all.csv
"""

import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from alphabet import NUM_CLASSES, alphabet_hash, decode_beam_search, decode_greedy
from dataset import (DEFAULT_REAL_VAL_FRACTION, LineFolderDataset, image_to_tensor, image_to_uint8, split_real,
                     warn_if_preprocess_differs)
from metrics import cer, edit_distance, wer
from lm_decode import CharNgramLM, decode_beam_search_lm
from model import load_model
from synthetic_data import default_font, load_words, make_sample


class Report:
    """Collects everything printed to the console so it can be saved as summary.txt."""

    def __init__(self):
        self.lines: list[str] = []
        self.numbers: dict = {}

    def out(self, text: str = ""):
        print(text)
        self.lines.append(text)


def _font(size: int):
    try:
        return ImageFont.truetype(default_font(), size)
    except Exception:
        return ImageFont.load_default()


def evaluate(model, n: int, get, device, rep: Report, slug: str, report_dir: str | None, show: int = 5,
             title: str = "", beam_width: int = 0, worst: int = 10, worst_by: str = "cer",
             beam_decode=None):
    """Prints CER / WER / exact matches (greedy decoding; with beam_width > 0 also beam search), a few examples and
    the worst lines, and writes the files described at the top of this file.
    get(i) -> (PIL line image, correct text, file name or '').
    beam_decode(log_probs [T, C], beam_width) -> text: the beam decoder (default: plain CTC beam search; main()
    passes the language-model decoder when --lm is given)."""
    beam_decode = beam_decode or (lambda lp, w: decode_beam_search(lp, beam_width=w))
    model.eval()
    records = []
    with torch.no_grad():
        for i in range(n):
            img, text, name = get(i)
            log_probs = model(image_to_tensor(img).unsqueeze(0).to(device))      # [T, 1, C]
            greedy = decode_greedy(log_probs.argmax(dim=2).squeeze(1).tolist())
            beam = beam_decode(log_probs.squeeze(1), beam_width) if beam_width > 0 else None
            records.append({"img": img, "name": name, "ref": text, "greedy": greedy, "beam": beam})

    refs = [r["ref"] for r in records]
    greedy = [r["greedy"] for r in records]
    beam = [r["beam"] for r in records] if beam_width > 0 else []

    def line(name, hyps):
        return (f"{name}: CER = {cer(refs, hyps):.3f}  WER = {wer(refs, hyps):.3f}  "
                f"(exact matches: {sum(r == h for r, h in zip(refs, hyps))}/{n})")

    rep.out(f"\n=== {title}: {n} samples ===")
    rep.out("  " + line("greedy", greedy))
    rep.numbers[slug] = {"samples": n, "greedy": {"cer": cer(refs, greedy), "wer": wer(refs, greedy),
                                                   "exact": sum(r == h for r, h in zip(refs, greedy))}}
    if beam_width > 0:
        rep.out("  " + line(f"beam{beam_width}", beam))
        rep.numbers[slug][f"beam{beam_width}"] = {"cer": cer(refs, beam), "wer": wer(refs, beam),
                                                  "exact": sum(r == h for r, h in zip(refs, beam))}
    best = beam if beam_width > 0 else greedy
    best_name = f"beam{beam_width}" if beam_width > 0 else "greedy"
    for r, h in list(zip(refs, best))[:show]:
        rep.out(f"  correct: {r}\n  model  : {h}\n")

    # per-line numbers (by the best decoding)
    for rec, hyp in zip(records, best):
        rec["hyp"] = hyp
        rec["edits"] = edit_distance(rec["ref"], hyp)
        rec["cer"] = rec["edits"] / max(len(rec["ref"]), 1)
    ranked = sorted((r for r in records if r["edits"] > 0),
                    key=(lambda r: (r["cer"], r["edits"])) if worst_by == "cer" else (lambda r: (r["edits"], r["cer"])),
                    reverse=True)
    top = ranked[:worst]
    wrong = len(ranked)

    if worst > 0:
        rep.out(f"  --- worst {len(top)} lines of '{title}' (ranked by {worst_by}, {best_name}; "
                f"{wrong} of {n} lines have at least one error) ---")
        for k, r in enumerate(top, 1):
            rep.out(f"  #{k} {r['name'] or '(synthetic)'}  CER={r['cer']:.2f}  edits={r['edits']}\n"
                    f"     correct: {r['ref']}\n     model  : {r['hyp']}")

    if report_dir is None:
        return
    os.makedirs(report_dir, exist_ok=True)

    # 1) every line
    with open(os.path.join(report_dir, f"samples_{slug}.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "correct", "greedy"] + ([f"beam{beam_width}"] if beam_width > 0 else [])
                   + [f"edits_{best_name}", f"cer_{best_name}", "exact"])
        for r in records:
            w.writerow([r["name"], r["ref"], r["greedy"]] + ([r["beam"]] if beam_width > 0 else [])
                       + [r["edits"], f"{r['cer']:.4f}", int(r["ref"] == r["hyp"])])

    # all bad lines, worst first (opened by verity_labels.py --worst ...)
    if ranked and any(r["name"] for r in ranked):
        with open(os.path.join(report_dir, f"bad_{slug}.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rank", "filename", "cer", "edits", "correct", "model"])
            for k, r in enumerate(ranked, 1):
                w.writerow([k, r["name"], f"{r['cer']:.4f}", r["edits"], r["ref"], r["hyp"]])
        rep.out(f"  all {len(ranked)} bad lines: {os.path.join(report_dir, f'bad_{slug}.csv')}")

    if not top:
        return

    # 2) the worst lines as text
    with open(os.path.join(report_dir, f"worst_{slug}.txt"), "w", encoding="utf-8") as f:
        f.write(f"Worst {len(top)} lines of '{title}' (ranked by {worst_by}, decoding: {best_name})\n\n")
        for k, r in enumerate(top, 1):
            f.write(f"#{k}  {r['name'] or '(synthetic)'}  CER={r['cer']:.3f}  edits={r['edits']}\n"
                    f"  correct: {r['ref']}\n  model  : {r['hyp']}\n\n")

    # 3) a picture per page: for every line the original, what the network sees, and the texts
    font = _font(16)
    max_w, strip_h, per_page = 1400, 70, 30
    for page, start in enumerate(range(0, len(top), per_page), 1):
        blocks = []
        for k, r in enumerate(top[start:start + per_page], start + 1):
            orig = r["img"].convert("L")
            net = Image.fromarray(255 - image_to_uint8(r["img"])[0].numpy())
            w_ = min(max(orig.width, 700), max_w)
            block = Image.new("L", (w_, strip_h + 2 * orig.height + 8), 255)
            d = ImageDraw.Draw(block)
            d.text((4, 2), f"#{k} {r['name'] or '(synthetic)'}  CER={r['cer']:.2f}  edits={r['edits']}", font=font, fill=0)
            d.text((4, 24), f"correct: {r['ref']}", font=font, fill=0)
            d.text((4, 46), f"model  : {r['hyp']}", font=font, fill=0)
            block.paste(orig.crop((0, 0, w_, orig.height)), (0, strip_h))
            block.paste(net.crop((0, 0, w_, net.height)), (0, strip_h + orig.height + 4))
            d.line([(0, block.height - 1), (w_, block.height - 1)], fill=120)
            blocks.append(block)
        canvas = Image.new("L", (max(b.width for b in blocks), sum(b.height for b in blocks)), 255)
        y = 0
        for b in blocks:
            canvas.paste(b, (0, y))
            y += b.height
        canvas.save(os.path.join(report_dir, f"worst_{slug}_p{page:02d}.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--real-data", type=str, default=os.path.join("data", "real_dataset"))
    parser.add_argument("--real-split", type=str, default="val", choices=["val", "train", "all"],
                        help="which real lines to measure on: the held-out validation part (default), "
                             "the part used in training, or all of them")
    parser.add_argument("--real-val-fraction", type=float, default=DEFAULT_REAL_VAL_FRACTION,
                        help="must be the same value as the one used in train.py")
    parser.add_argument("--synthetic", type=int, default=200,
                        help="how many fresh synthetic samples to check (0 = skip)")
    parser.add_argument("--beam-width", type=int, default=0,
                        help="also measure CTC beam search with this width (0 = greedy only; beam search is slow)")
    parser.add_argument("--lm", type=str, default=None,
                        help="character language model from build_lm.py: the beam column then uses CTC beam search "
                             "+ this LM (lm_decode.py). Sets --beam-width to 10 if it is 0")
    parser.add_argument("--lm-alpha", type=float, default=0.5, help="weight of the language model")
    parser.add_argument("--lm-beta", type=float, default=1.0, help="bonus per character (against dropped letters)")
    parser.add_argument("--show", type=int, default=5, help="how many examples to print per set")
    parser.add_argument("--worst", type=int, default=10,
                        help="how many of the worst lines to list per set (0 = none)")
    parser.add_argument("--worst-by", type=str, default="cer", choices=["cer", "edits"],
                        help="rank the worst lines by their CER (default) or by the absolute number of edits")
    parser.add_argument("--report-dir", type=str, default=None,
                        help="folder for the report files (default: reports/<checkpoint>_<date_time>)")
    parser.add_argument("--no-report", action="store_true", help="do not write any files, console only")
    args = parser.parse_args()

    random.seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # load_model understands both checkpoint formats (and x_stride) and checks the alphabet.
    model = load_model(args.checkpoint, NUM_CLASSES, device, alphabet_hash())
    warn_if_preprocess_differs(model.meta, args.checkpoint)

    beam_decode = None
    if args.lm:
        lm = CharNgramLM.load(args.lm)
        args.beam_width = args.beam_width or 10
        print(f"Language model: {args.lm} (order {lm.order}), alpha={args.lm_alpha}, beta={args.lm_beta}, "
              f"beam width {args.beam_width}")

        def beam_decode(lp, w):
            return decode_beam_search_lm(lp, lm, args.lm_alpha, args.lm_beta, w)

    report_dir = None
    if not args.no_report:
        stem = os.path.splitext(os.path.basename(args.checkpoint))[0]
        report_dir = args.report_dir or os.path.join("reports", f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}")
    rep = Report()

    if os.path.exists(os.path.join(args.real_data, "labels.csv")):
        real = LineFolderDataset(args.real_data)
        train_idx, val_idx = split_real(real, args.real_val_fraction)
        chosen = {"val": val_idx, "train": train_idx, "all": list(range(len(real)))}[args.real_split]
        if chosen:
            def get_real(i):
                k = chosen[i]
                img, text = real.load(k)
                return img, text, real.samples[k][0]
            evaluate(model, len(chosen), get_real, device, rep, f"real_{args.real_split}", report_dir,
                     show=args.show, beam_width=args.beam_width, worst=args.worst, worst_by=args.worst_by,
                     beam_decode=beam_decode, title=f"REAL ({args.real_split}, {len(chosen)} of {len(real)} lines)")
        else:
            rep.out(f"No real lines in the '{args.real_split}' part (fraction {args.real_val_fraction}).")
    if args.synthetic > 0:
        words = load_words()

        def get_synth(i):
            img, text = make_sample(words)
            return img, text, ""
        evaluate(model, args.synthetic, get_synth, device, rep, "synthetic", report_dir, show=args.show,
                 beam_width=args.beam_width, worst=args.worst, worst_by=args.worst_by,
                 beam_decode=beam_decode, title="SYNTHETIC (fresh)")

    if report_dir is not None:
        os.makedirs(report_dir, exist_ok=True)
        with open(os.path.join(report_dir, "summary.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(rep.lines) + "\n")
        with open(os.path.join(report_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump({"checkpoint": args.checkpoint, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "settings": vars(args), "preprocess": (model.meta or {}).get("preprocess"),
                       "results": rep.numbers}, f, indent=1, ensure_ascii=False)
        print(f"\nReport saved to: {report_dir}")
