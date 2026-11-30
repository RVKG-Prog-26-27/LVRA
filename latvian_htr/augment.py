"""
Augmentation of REAL handwriting lines (used in training only).

There are only a few thousand real lines, so without augmentation the network quickly memorises them. Every
time a real line is read for training, it is slightly changed: stretched, sheared, rotated, shaded, blurred, ...
The text of the line stays the same, so the label remains valid. All changes are small (a line must stay readable).

Everything random goes through `random`, as in synthetic_data.py: one random.seed() makes a run reproducible.
The augmentation is applied BEFORE the black-and-white conversion (dataset.image_to_uint8), so it also trains
the network to cope with shadows, noise and blur that the binariser has to handle.
"""
import io
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

TARGET_HEIGHT = 64  # must equal synthetic_data.TARGET_HEIGHT (checked in dataset.py)


def _chance(p: float, strength: float) -> bool:
    return random.random() < min(1.0, p * strength)


def augment_line(img: Image.Image, strength: float = 1.0) -> Image.Image:
    """img: a line of any height; returns a grayscale line of height TARGET_HEIGHT.
    strength scales the probability of every change (0 = nothing is changed except the resize)."""
    img = img.convert("L")
    bg = int(np.percentile(np.asarray(img), 90))          # paper colour, used to fill new corners
    w, h = img.size

    # --- geometry (written text is stretched / slanted / rotated differently by every person) ---
    if _chance(0.6, strength):                            # horizontal stretch
        img = img.resize((max(8, int(w * random.uniform(0.85, 1.2))), h), Image.BILINEAR)
        w, h = img.size
    if _chance(0.4, strength):                            # shear (slant of the handwriting)
        k = random.uniform(-0.15, 0.15)
        pad = int(abs(k) * h) + 1
        img = img.transform((w + pad, h), Image.AFFINE, (1, k, -pad / 2 - k * h / 2, 0, 1, 0),
                            Image.BILINEAR, fillcolor=bg)
        w, h = img.size
    if _chance(0.5, strength):                            # small rotation
        img = img.rotate(random.uniform(-2.5, 2.5), resample=Image.BILINEAR, expand=True, fillcolor=bg)
        w, h = img.size
    if _chance(0.3, strength):                            # slight perspective (photo taken at an angle)
        def dx():
            return random.uniform(-0.01, 0.01) * w

        def dy():
            return random.uniform(-0.06, 0.06) * h
        quad = (dx(), dy(), dx(), h + dy(), w + dx(), h + dy(), w + dx(), dy())
        img = img.transform((w, h), Image.QUAD, quad, Image.BILINEAR, fillcolor=bg)
    if _chance(0.4, strength):                            # empty margins above / below (smaller text)
        top, bot = int(h * random.uniform(0, 0.15)), int(h * random.uniform(0, 0.15))
        canvas = Image.new("L", (w, h + top + bot), bg)
        canvas.paste(img, (0, top))
        img = canvas
        w, h = img.size

    if h != TARGET_HEIGHT:                                # back to the network's height
        img = img.resize((max(1, int(w * TARGET_HEIGHT / h)), TARGET_HEIGHT), Image.BILINEAR)
    w, h = img.size

    # --- pen and paper ---
    # Strokes are only made thinner rarely: thin pencil lines can vanish after the black-and-white conversion.
    if _chance(0.2, strength):                            # thicker strokes (ink is dark, MinFilter spreads it)
        img = img.filter(ImageFilter.MinFilter(3))
    elif _chance(0.06, strength):                         # thinner strokes
        img = img.filter(ImageFilter.MaxFilter(3))
    if _chance(0.6, strength):                            # contrast / brightness
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.75, 1.25))
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.85, 1.1))
    if _chance(0.5, strength):                            # uneven light: a shadow gradient along the line
        arr = np.asarray(img, dtype=np.float32)
        gx = np.linspace(random.uniform(0.7, 1.0), random.uniform(0.7, 1.0), w, dtype=np.float32)[None, :]
        gy = np.linspace(random.uniform(0.85, 1.0), random.uniform(0.85, 1.0), h, dtype=np.float32)[:, None]
        img = Image.fromarray(np.clip(arr * gx * gy, 0, 255).astype(np.uint8))

    # --- camera ---
    if _chance(0.25, strength):
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.8)))
    if _chance(0.4, strength):
        rng = np.random.default_rng(random.getrandbits(64))
        arr = np.asarray(img, dtype=np.float32) + rng.standard_normal((h, w), dtype=np.float32) * random.uniform(2, 8)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if _chance(0.2, strength):
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=random.randint(35, 85))
        buf.seek(0)
        img = Image.open(buf).convert("L")
    return img
