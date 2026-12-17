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

# --- letter-shape warp (warp_line), against look-alike cursive letters (a/o, n/r, u/a, a/e, z/r, k/n, m/n, d/t) ---
# The network mixes up letters that differ in one small detail: an "a" with or without its tail, an "n" with a short
# second hump, an "u" whose top is nearly closed. A global stretch or shear changes the whole line the same way and
# never shows it such in-between shapes. warp_line bends the letters themselves, each one differently:
#   * elastic distortion: a smooth random displacement field with knots every ELASTIC_GRID px, so loops open and
#     close a little, humps get taller / flatter, tails get longer / shorter;
#   * local slant: the slant drifts along the line (every word / letter a bit differently, like real writing);
#   * x-height drift: letters grow / shrink smoothly along the line.
# The displacement stays at ELASTIC_ALPHA px (~5% of the 64 px line): enough to vary a letter, not enough to turn an
# "o" into an "a". If the network starts to do worse, lower ELASTIC_ALPHA first.
ELASTIC_GRID = (6.0, 12.0)    # px between the knots of the random field (letters are ~20-30 px wide at 64 px)
ELASTIC_ALPHA = (0.5, 1.5)    # px: standard deviation of the displacement at a knot
SLANT_STEP = (25.0, 80.0)     # px over which the local slant changes (about a letter ... a word)
SLANT_AMP = (0.04, 0.18)      # max change of the slant (dx per px of height) on top of the global shear
XHEIGHT_AMP = (0.0, 0.08)     # max relative change of the letter height along the line


def _chance(p: float, strength: float) -> bool:
    return random.random() < min(1.0, p * strength)


def _smooth_field(shape: tuple[int, int], step: float, sd: float, rng: np.random.Generator) -> np.ndarray:
    """A smooth random float32 field of shape (h, w): normal noise on a coarse grid (one knot every `step` px),
    scaled up with bicubic interpolation. h = 1 gives a smooth curve along the width."""
    h, w = shape
    gh, gw = max(2, int(round(h / step)) + 2), max(2, int(round(w / step)) + 2)
    if h == 1:
        gh = 1
    knots = (rng.standard_normal((gh, gw)) * sd).astype(np.float32)
    return np.asarray(Image.fromarray(knots, mode="F").resize((w, h), Image.BICUBIC), dtype=np.float32)


def _remap(arr: np.ndarray, sx: np.ndarray, sy: np.ndarray, fill: float) -> np.ndarray:
    """Bilinear sampling: out[y, x] = arr[sy[y, x], sx[y, x]]; points outside the picture get `fill`."""
    h, w = arr.shape
    x0, y0 = np.floor(sx).astype(np.int32), np.floor(sy).astype(np.int32)
    fx, fy = sx - x0, sy - y0
    src = np.pad(arr.astype(np.float32), 1, mode="constant", constant_values=fill)   # 1 px of paper around
    x0 = np.clip(x0 + 1, 0, w)
    y0 = np.clip(y0 + 1, 0, h)
    x1, y1 = np.minimum(x0 + 1, w + 1), np.minimum(y0 + 1, h + 1)
    top = src[y0, x0] * (1 - fx) + src[y0, x1] * fx
    bot = src[y1, x0] * (1 - fx) + src[y1, x1] * fx
    out = top * (1 - fy) + bot * fy
    outside = (sx < -1) | (sx > w) | (sy < -1) | (sy > h)
    out[outside] = fill
    return out


XHEIGHT_REF = 16.0            # px: the x-height (height of a, o, n ...) that ELASTIC_GRID / ELASTIC_ALPHA are made for


def _letter_scale(arr: np.ndarray, fill: int) -> float:
    """Approximate x-height of the writing / XHEIGHT_REF, clipped to 0.5..1.2. The x-height is the number of rows
    where the ink is dense (at least half of a dense row): the band of the small letters. The 4th densest row is the
    reference, so one ruled line or underline does not count as the densest row."""
    rows = (arr < fill - 40).sum(axis=1).astype(np.float32)
    ref = np.sort(rows)[-4] if len(rows) >= 4 else rows.max()
    if ref <= 0:
        return 1.0
    core = int((rows >= 0.5 * ref).sum())
    return float(np.clip(core / XHEIGHT_REF, 0.5, 1.2))


def warp_line(img: Image.Image, fill: int | None = None, elastic: bool = True, slant: bool = True,
              xheight: bool = True) -> Image.Image:
    """Bends the letters of a grayscale line (see ELASTIC_* / SLANT_* / XHEIGHT_AMP above). The size of the
    picture does not change. fill: paper colour for the pixels pulled in from outside (default: estimated)."""
    img = img.convert("L")
    arr = np.asarray(img)
    h, w = arr.shape
    if fill is None:
        fill = int(np.percentile(arr, 90))
    rng = np.random.default_rng(random.getrandbits(64))
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    yc = ys - (h - 1) / 2.0                                   # height relative to the middle of the line
    dx = np.zeros((h, w), np.float32)
    dy = np.zeros((h, w), np.float32)
    if slant:                                                 # slant k(x): dx = k * height
        k = _smooth_field((1, w), random.uniform(*SLANT_STEP), random.uniform(*SLANT_AMP) / 2, rng)
        dx += k * yc
    if xheight:                                               # size s(x): dy = s * height
        s = _smooth_field((1, w), random.uniform(*SLANT_STEP) * 2, random.uniform(*XHEIGHT_AMP) / 2, rng)
        dy += s * yc
    if elastic:
        # The field is scaled to the size of the letters: small writing (a long line squeezed to 64 px) gets a
        # finer and weaker field, otherwise its letters would be bent beyond recognition.
        scale = _letter_scale(arr, fill)
        step, alpha = random.uniform(*ELASTIC_GRID) * scale, random.uniform(*ELASTIC_ALPHA) * scale
        dx += _smooth_field((h, w), step, alpha, rng)
        dy += _smooth_field((h, w), step, alpha, rng)
    out = _remap(arr, xs + dx, ys + dy, float(fill))
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))


def augment_line(img: Image.Image, strength: float = 0.5) -> Image.Image:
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

    # --- letter shapes (look-alike cursive letters, see warp_line) ---
    if _chance(0.5, strength):
        img = warp_line(img, fill=bg)

    # --- pen and paper ---
    # The stroke width changes the look of a, o, e, n, r a lot (a thick pen closes small loops and gaps). A blend
    # between the line and its 3x3 Min/Max filter gives every width in between, not just +-1 px.
    # Strokes are only made thinner rarely and gently: thin pencil lines can vanish after the black-and-white conversion.
    if _chance(0.35, strength):                           # thicker strokes (ink is dark, MinFilter spreads it)
        img = Image.blend(img, img.filter(ImageFilter.MinFilter(3)), random.uniform(0.35, 1.0))
    elif _chance(0.1, strength):                          # thinner strokes
        img = Image.blend(img, img.filter(ImageFilter.MaxFilter(3)), random.uniform(0.2, 0.6))
    if _chance(0.6, strength):                            # contrast / brightness
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.9, 1.25))
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.85, 1.1))
    if _chance(0.5, strength):                            # uneven light: a shadow gradient along the line
        arr = np.asarray(img, dtype=np.float32)
        gx = np.linspace(random.uniform(0.7, 1.0), random.uniform(0.7, 1.0), w, dtype=np.float32)[None, :]
        gy = np.linspace(random.uniform(0.85, 1.0), random.uniform(0.85, 1.0), h, dtype=np.float32)[:, None]
        img = Image.fromarray(np.clip(arr * gx * gy, 0, 255).astype(np.uint8))

    # --- camera ---
    if _chance(0.25, strength):                           # out of focus / motion: small details (an "a" tail) blur
        if random.random() < 0.7:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.9)))
        else:                                             # horizontal motion blur (hand shake while taking the photo)
            row = random.choice([[0, 1, 1, 1, 0], [1, 1, 1, 1, 1]])
            img = img.filter(ImageFilter.Kernel((5, 5), [0] * 10 + row + [0] * 10, scale=sum(row)))
    if _chance(0.4, strength):
        rng = np.random.default_rng(random.getrandbits(64))
        arr = np.asarray(img, dtype=np.float32) + rng.standard_normal((h, w), dtype=np.float32) * random.uniform(2, 8)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if _chance(0.2, strength):
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=random.randint(50, 90))
        buf.seek(0)
        img = Image.open(buf).convert("L")
    return img
