"""
Shows what the network actually "sees" after the black-and-white conversion (dataset.image_to_uint8).
Run it on your real photos BEFORE training and look at the result: the strokes (thin ones, diacritics, dots)
must not disappear, and grid lines or shadows must not turn into ink.

    python preview_preprocess.py data/real_dataset/images                 # 30 random lines -> preprocess_preview.png
    python preview_preprocess.py data/real_dataset/images --n 60 --seed 3
    python preview_preprocess.py line1.png line2.png --out check.png      # specific files
    python preview_preprocess.py data/real_dataset/images --augment       # also apply the training augmentation

In the picture every pair of rows is one line: the original (scaled to the network's height) above and the
network's input below (ink = black). Lines whose result has suspiciously little or much ink are listed in the console.
"""
import argparse
import glob
import os
import random

import numpy as np
from PIL import Image

from augment import augment_line
from dataset import BW_MIN_T, PREPROCESS_MODE, image_to_uint8, open_line_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="image files or folders with images")
    parser.add_argument("--n", type=int, default=30, help="how many lines to show (random choice from folders)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-width", type=int, default=900, help="lines wider than this are cut on the right")
    parser.add_argument("--augment", action="store_true", help="apply the training augmentation before the conversion")
    parser.add_argument("--out", type=str, default="preprocess_preview.png")
    args = parser.parse_args()

    files = []
    for p in args.paths:
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "**", "*.png"), recursive=True)
                            + glob.glob(os.path.join(p, "**", "*.jpg"), recursive=True))
        else:
            files.append(p)
    files = [f for f in files if os.sep + "_originals" + os.sep not in f]
    if not files:
        raise SystemExit("No images found.")
    random.seed(args.seed)
    if len(files) > args.n:
        files = random.sample(files, args.n)

    print(f"Preprocessing mode: {PREPROCESS_MODE} (BW_MIN_T = {BW_MIN_T}); {len(files)} lines")
    width = min(args.max_width, 2000)
    rows, flagged = [], []
    for f in files:
        img = open_line_image(f)
        if args.augment:
            img = augment_line(img)
        net = 255 - image_to_uint8(img)[0].numpy()                 # ink = black, like on paper
        ink = float((net < 128).mean())
        if ink < 0.01 or ink > 0.35:
            flagged.append((f, ink))
        orig = np.asarray(img.convert("L"))

        def fit(a):
            a = a[:, :width]
            return np.pad(a, ((0, 0), (0, width - a.shape[1])), constant_values=255)
        rows += [fit(orig), fit(net), np.full((6, width), 120, np.uint8)]
    Image.fromarray(np.vstack(rows)).save(args.out)
    print(f"Saved {args.out}")
    if flagged:
        print("Check these lines (almost no ink = strokes may have been lost; a lot of ink = background became ink):")
        for f, ink in flagged:
            print(f"  {f}: ink = {ink:.1%}")


if __name__ == "__main__":
    main()
