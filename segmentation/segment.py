"""
Line segmentation for LVRA with Kraken 7.3.

Takes a photo of handwriting and saves one image per text line, top line first:

    python segment.py photo.jpg                      -> output/photo/line_01.png, line_02.png, ...
    python segment.py photo1.jpg photo2.png          -> one output folder per photo
    python segment.py my_photos/                     -> every .jpg / .jpeg / .png in the folder
    python segment.py photo.jpg --out results        -> results/photo/line_01.png, ...

How it works:

 1. Kraken's baseline segmenter (the default model that ships with Kraken) finds every text line
    and returns its baseline and a polygon around it.
 2. The lighting is evened out the same way the web app does it: the paper brightness is estimated
    in small blocks and every pixel is divided by it, so the paper becomes white and shadows disappear.
 3. Each line is cut out of the photo. Everything outside the line's polygon is painted white, so parts
    of the lines above and below never get into the image.
 4. A tilted line is turned level using its baseline.
 5. Only the ink is kept (grown by 2 pixels), the rest becomes pure white, like in the web app.
    This also removes faint ruled lines and paper texture.
 6. The crop is trimmed to the line's ink and gets the same margin as the web app and the training
    images: 30% of the line height on the left and right, 25% on the top and bottom.

The line images are greyscale PNGs (black ink on white). The CRNN scales them to its own height itself,
so they are saved at their natural size.
"""

import argparse
import sys
from importlib import resources
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from kraken import blla
from kraken.lib import vgsl

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}

# The same margins as web-app/src/image/lineSegmentation.ts
PAD_X = 0.30
PAD_Y = 0.25
# Lines tilted less than this are not rotated (also the web app's limit).
MIN_TILT_DEGREES = 0.4


def load_model(path: str | None) -> vgsl.TorchVGSLModel:
    """Kraken's default segmentation model, or another one given with --model."""
    model_path = path or resources.files("kraken").joinpath("blla.mlmodel")
    return vgsl.TorchVGSLModel.load_model(model_path)


def normalize_lighting(gray: np.ndarray) -> np.ndarray:
    """Divide every pixel by the local paper brightness (step 1 of the web app)."""
    height, width = gray.shape
    block = max(8, round(min(width, height) / 60))
    bh = -(-height // block)
    bw = -(-width // block)

    # Brightest pixel per block = paper there (pen strokes are thinner than a block).
    padded = np.full((bh * block, bw * block), 0, dtype=np.uint8)
    padded[:height, :width] = gray
    paper = padded.reshape(bh, block, bw, block).max(axis=(1, 3))

    # A block that is all ink would look dark: take the brightest of its neighbours as well.
    grown = paper.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            grown = np.maximum(grown, np.roll(np.roll(paper, dy, axis=0), dx, axis=1))

    paper_full = np.asarray(
        Image.fromarray(grown).resize((width, height), Image.BILINEAR), dtype=np.float32
    )
    out = gray.astype(np.float32) / np.maximum(paper_full, 1.0) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def ink_threshold(gray: np.ndarray) -> int:
    """Otsu's method: the brightness that best separates ink from paper."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    levels = np.arange(256)
    weight_dark = np.cumsum(hist)
    sum_dark = np.cumsum(hist * levels)
    weight_light = total - weight_dark
    mean_dark = sum_dark / np.maximum(weight_dark, 1)
    mean_light = (sum_dark[-1] - sum_dark) / np.maximum(weight_light, 1)
    between = weight_dark * weight_light * (mean_dark - mean_light) ** 2
    return int(np.argmax(between))


def baseline_angle(baseline: list[tuple[int, int]]) -> float:
    """Tilt of the baseline in degrees (positive = the line goes down to the right)."""
    points = np.asarray(baseline, dtype=np.float64)
    if len(points) < 2 or np.ptp(points[:, 0]) == 0:
        return 0.0
    slope = np.polyfit(points[:, 0], points[:, 1], 1)[0]
    return float(np.degrees(np.arctan(slope)))


def cut_line(page: Image.Image, boundary: list[tuple[int, int]], baseline: list[tuple[int, int]],
             threshold: int) -> Image.Image | None:
    """One line image: polygon masked, levelled, trimmed to the ink, with the web app's margin."""
    xs = [p[0] for p in boundary]
    ys = [p[1] for p in boundary]
    x0, y0 = max(0, min(xs)), max(0, min(ys))
    x1, y1 = min(page.width, max(xs) + 1), min(page.height, max(ys) + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None

    region = page.crop((x0, y0, x1, y1))
    mask = Image.new("L", region.size, 0)
    ImageDraw.Draw(mask).polygon([(x - x0, y - y0) for x, y in boundary], fill=255)
    white = Image.new("L", region.size, 255)
    line = Image.composite(region, white, mask)

    angle = baseline_angle(baseline)
    if abs(angle) > MIN_TILT_DEGREES:
        line = line.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=255)

    pixels = np.asarray(line)
    ink_rows = np.where((pixels < threshold).any(axis=1))[0]
    ink_cols = np.where((pixels < threshold).any(axis=0))[0]
    if len(ink_rows) == 0:
        return None

    top, bottom = ink_rows[0], ink_rows[-1] + 1
    left, right = ink_cols[0], ink_cols[-1] + 1
    line_height = bottom - top
    pad_x = round(line_height * PAD_X)
    pad_y = round(line_height * PAD_Y)

    # Like the web app: keep only the ink (grown by 2 pixels for the soft stroke edges), paper is pure white.
    # This also removes faint ruled lines and paper texture.
    ink_mask = Image.fromarray(((pixels < threshold) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))
    line = Image.composite(line, Image.new("L", line.size, 255), ink_mask)

    ink = line.crop((left, top, right, bottom))
    out = Image.new("L", (ink.width + 2 * pad_x, ink.height + 2 * pad_y), 255)
    out.paste(ink, (pad_x, pad_y))
    return out


def segment_photo(path: Path, out_root: Path, model: vgsl.TorchVGSLModel, device: str) -> int:
    """Segments one photo and saves its lines. Returns the number of lines saved."""
    photo = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    result = blla.segment(photo, model=model, device=device)

    page = normalize_lighting(np.asarray(photo.convert("L")))
    threshold = ink_threshold(page)
    page_image = Image.fromarray(page)

    out_dir = out_root / path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("line_*.png"):
        old.unlink()

    lines = [line for line in result.lines if line.boundary and line.baseline]
    crops = [cut_line(page_image, line.boundary, line.baseline, threshold) for line in lines]
    crops = [c for c in crops if c is not None]

    digits = max(2, len(str(len(crops))))
    for number, crop in enumerate(crops, start=1):
        crop.save(out_dir / f"line_{number:0{digits}d}.png")
    return len(crops)


def collect_photos(inputs: list[str]) -> list[Path]:
    photos = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            photos += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_TYPES)
        elif p.is_file():
            photos.append(p)
        else:
            print(f"Not found: {p}", file=sys.stderr)
    return photos


def main():
    parser = argparse.ArgumentParser(description="Cut handwriting photos into line images with Kraken.")
    parser.add_argument("inputs", nargs="+", help="photo files or folders with photos")
    parser.add_argument("--out", default="output", help="where the line folders go (default: output)")
    parser.add_argument("--model", default=None, help="another Kraken segmentation model (default: Kraken's own)")
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    args = parser.parse_args()

    photos = collect_photos(args.inputs)
    if not photos:
        raise SystemExit("No photos found.")

    print("Loading the segmentation model...")
    model = load_model(args.model)
    out_root = Path(args.out)

    for photo in photos:
        try:
            count = segment_photo(photo, out_root, model, args.device)
            print(f"{photo.name}: {count} lines -> {out_root / photo.stem}")
        except Exception as error:  # one bad photo should not stop the rest
            print(f"{photo.name}: failed ({error})", file=sys.stderr)


if __name__ == "__main__":
    main()
