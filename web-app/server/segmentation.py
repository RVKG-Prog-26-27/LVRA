"""
Splits a photo of handwriting into one image per text line, on the server.

It started as the line splitter that ran in the browser
(web-app/src/image/lineSegmentation.ts), moved to Python with numpy and
Pillow (no OpenCV, no SciPy: the free PythonAnywhere disk is small). The
lines themselves are now found by a small neural network run with
onnxruntime (line_detector.py).

How it works:

 1. Even out the lighting: estimate the paper brightness in small blocks
    and divide every pixel by it. Paper becomes white, shadows disappear.
 2. Mark ink pixels (darker than a threshold found with Otsu's method).
 3. Find the separate ink shapes (connected components). Throw away shapes
    that are not writing: anything at the left or right edge of the photo
    (table, neighbouring page, fingers), large shapes at the top or bottom
    edge, page outlines, long printed or ruled lines, filled patches.
 3b. Measure how much the writing is tilted (up to 12 degrees either way)
    and straighten the photo, so the lines run level.
 4. Find the lines with a small neural network (line_detector.py, the
    PaddleOCR text detector). It marks a thin band through the middle of
    every text line. Each ink shape goes to the band it touches. Parts of one
    line found as separate bands (a wide gap between words) are joined when
    they lie at the same height.
 5. Add the shapes that touch no band (Latvian diacritics such as ā, š, ģ,
    ķ, ļ, ņ, dots, commas) to the nearest line, preferring the line below
    them. A tall shape that reaches into two bands (a long descender
    touching the line below) is cut between them.

Before the network, steps 4 and 5 grouped the shapes by rules alone. On
real handwriting that turned diacritics floating above a line (the hacek
of Š, the macron of ā) into "lines" of their own and took them away from
their letters. The network knows where the lines are, so a mark between
two lines can only go to one of them.
 6. Cut out each line with a margin. The ink of the lines above and below
    that falls inside the rectangle is painted white, so every image holds
    exactly one line.

Step 6 is where the old browser version lost letters: it kept ONLY the ink
it had detected and painted everything else white, so a faint stroke, a
light pen or a letter thrown away in step 3 vanished into the background.
Now the line keeps (a) its own ink with a wider soft edge, (b) faint
letter-sized marks inside its letter band and (c) letter-sized shapes that
step 3 threw away but that sit right inside the line. Only other lines' ink
and real non-writing (ruled lines, fingers, page edges) is removed.

The result is a greyscale crop (paper white, ink dark), the same kind of
picture the line images always were. htr_numpy.prepare_line() then turns
it into the network input the checkpoint expects (grey or black/white).
"""

import math

import numpy as np
from PIL import Image

MAX_TILT_DEG = 12.0
TILT_STEP_DEG = 0.25


# ---------------------------------------------------------------- steps 1-2

def to_gray(img):
    """Pillow image -> float32 [H, W] brightness 0..255 (ITU-R BT.601, like the browser version)."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def normalize_lighting(gray):
    """Step 1: divide by the local paper brightness. Returns 0..1, paper = 1."""
    height, width = gray.shape
    block = max(8, round(min(width, height) / 60))
    bw = math.ceil(width / block)
    bh = math.ceil(height / block)

    # Brightest pixel per block = paper there (pen strokes are thinner than a block).
    padded = np.zeros((bh * block, bw * block), dtype=np.float32)
    padded[:height, :width] = gray
    maxes = padded.reshape(bh, block, bw, block).max(axis=(1, 3))

    # 3 x 3 average of the block map, counting only blocks inside the picture.
    p = np.pad(maxes, 1)
    ones = np.pad(np.ones_like(maxes), 1)
    total = sum(p[dy:dy + bh, dx:dx + bw] for dy in range(3) for dx in range(3))
    count = sum(ones[dy:dy + bh, dx:dx + bw] for dy in range(3) for dx in range(3))
    bg = total / count

    # Bilinear interpolation of the block map back to full size.
    fy = np.clip((np.arange(height) + 0.5) / block - 0.5, 0, bh - 1)
    fx = np.clip((np.arange(width) + 0.5) / block - 0.5, 0, bw - 1)
    y0 = np.floor(fy).astype(int)
    x0 = np.floor(fx).astype(int)
    y1 = np.minimum(y0 + 1, bh - 1)
    x1 = np.minimum(x0 + 1, bw - 1)
    ty = (fy - y0)[:, None]
    tx = (fx - x0)[None, :]
    top = bg[y0][:, x0] * (1 - tx) + bg[y0][:, x1] * tx
    bottom = bg[y1][:, x0] * (1 - tx) + bg[y1][:, x1] * tx
    paper = np.maximum(top * (1 - ty) + bottom * ty, 1.0)
    return np.minimum(1.0, gray / paper).astype(np.float32)


def ink_threshold(norm):
    """Step 2: Otsu threshold on the normalised image, limited to a sensible range."""
    bins = 256
    idx = np.minimum(bins - 1, np.floor(norm * (bins - 1)).astype(np.int64))
    hist = np.bincount(idx.ravel(), minlength=bins).astype(np.float64)
    total = norm.size
    levels = np.arange(bins, dtype=np.float64)
    w_b = np.cumsum(hist)
    sum_b = np.cumsum(hist * levels)
    w_f = total - w_b
    valid = (w_b > 0) & (w_f > 0)
    best_t = bins * 0.7
    if valid.any():
        m_b = np.where(valid, sum_b / np.maximum(w_b, 1), 0)
        m_f = np.where(valid, (sum_b[-1] - sum_b) / np.maximum(w_f, 1), 0)
        between = np.where(valid, w_b * w_f * (m_b - m_f) ** 2, -1)
        if between.max() > 0:
            best_t = float(np.argmax(between))
    # Keep light notebook grid lines and paper texture out of the ink.
    return min(0.75, max(0.45, best_t / (bins - 1)))


# ---------------------------------------------------------------- step 3: shapes

class Shapes:
    """Connected ink shapes. Arrays indexed by shape number - 1 (label 0 = no ink)."""

    def __init__(self, x0, x1, y0, y1, area):
        self.x0, self.x1, self.y0, self.y1, self.area = x0, x1, y0, y1, area
        self.keep = np.ones(len(area), dtype=bool)

    def __len__(self):
        return len(self.area)

    def w(self, i):
        return int(self.x1[i] - self.x0[i] + 1)

    def h(self, i):
        return int(self.y1[i] - self.y0[i] + 1)

    def cy(self, i):
        return (self.y0[i] + self.y1[i]) / 2

    def cx(self, i):
        return (self.x0[i] + self.x1[i]) / 2


def find_shapes(ink):
    """
    Labels every ink pixel with its shape number (8-connected), like a flood
    fill, but on runs of ink in each row (much faster in Python): runs that
    touch in neighbouring rows belong to the same shape.
    Returns (labels int32 [H, W], Shapes). Shapes are numbered in reading
    order of their first pixel, as in the browser version.
    """
    height, width = ink.shape
    stride = width + 2
    flat = np.zeros((height, stride), dtype=np.int8)
    flat[:, 1:-1] = ink
    d = np.diff(flat.ravel())
    starts = np.flatnonzero(d == 1) + 1      # first ink pixel of each run (in the padded grid)
    ends = np.flatnonzero(d == -1)           # last ink pixel of each run
    n = len(starts)
    if n == 0:
        empty = np.zeros(0, dtype=np.int64)
        return np.zeros((height, width), dtype=np.int32), Shapes(empty, empty, empty, empty, empty)
    ry = starts // stride
    rxs = starts % stride - 1
    rxe = ends % stride - 1

    # Runs of the row above that touch each run (8-connected: one pixel diagonal gap is still touching).
    key_s = ry * stride + rxs
    key_e = ry * stride + rxe
    lo = np.searchsorted(key_e, (ry - 1) * stride + rxs - 1, side="left")
    hi = np.searchsorted(key_s, (ry - 1) * stride + rxe + 1, side="right")
    cnt = np.where(ry > 0, np.maximum(hi - lo, 0), 0)

    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if cnt.sum():
        b = np.repeat(np.arange(n), cnt)
        offs = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        a = np.repeat(lo, cnt) + offs
        for i, j in zip(a.tolist(), b.tolist()):
            ri, rj = find(i), find(j)
            if ri != rj:
                if ri < rj:
                    parent[rj] = ri
                else:
                    parent[ri] = rj
    roots = np.array([find(i) for i in range(n)])
    # Number the shapes by their first run (reading order).
    uniq, label_of_run = np.unique(roots, return_inverse=True)
    k = len(uniq)
    run_len = rxe - rxs + 1

    x0 = np.full(k, width, dtype=np.int64)
    x1 = np.full(k, -1, dtype=np.int64)
    y0 = np.full(k, height, dtype=np.int64)
    y1 = np.full(k, -1, dtype=np.int64)
    np.minimum.at(x0, label_of_run, rxs)
    np.maximum.at(x1, label_of_run, rxe)
    np.minimum.at(y0, label_of_run, ry)
    np.maximum.at(y1, label_of_run, ry)
    area = np.bincount(label_of_run, weights=run_len, minlength=k).astype(np.int64)

    labels = np.zeros(height * width, dtype=np.int32)
    pix_run = np.repeat(np.arange(n), run_len)
    pix_off = np.arange(run_len.sum()) - np.repeat(np.cumsum(run_len) - run_len, run_len)
    pix = ry[pix_run] * width + rxs[pix_run] + pix_off
    labels[pix] = label_of_run[pix_run] + 1
    return labels.reshape(height, width), Shapes(x0, x1, y0, y1, area)


def _median(values):
    if len(values) == 0:
        return 0
    s = sorted(values)
    return s[len(s) // 2]


def _weighted_median(values, weights):
    if len(values) == 0:
        return 0
    order = np.argsort(values, kind="stable")
    total = float(np.sum(weights))
    acc = 0.0
    for i in order:
        acc += weights[i]
        if acc >= total / 2:
            return values[i]
    return values[order[-1]]


def drop_non_text(shapes, width, height, check_edges=True):
    """Step 3: marks shapes that are not writing (keep = False). Returns the typical letter height."""
    w = shapes.x1 - shapes.x0 + 1
    h = shapes.y1 - shapes.y0 + 1
    area = shapes.area
    keep = shapes.keep
    keep &= area >= 3  # noise
    if check_edges:
        at_side = (shapes.x0 == 0) | (shapes.x1 == width - 1)          # table, neighbouring page, fingers
        at_tb = (shapes.y0 == 0) | (shapes.y1 == height - 1)
        keep &= ~at_side
        keep &= ~(at_tb & ((w > width * 0.2) | (h > height * 0.2)))
        keep &= ~((w > width * 0.5) & (h > height * 0.25))              # page outline
    # Typical height of the writing: the median height, where bigger shapes count more.
    cand = keep & (area >= 12) & (h >= 4) & (h < height * 0.2)
    lh = _weighted_median(h[cand], area[cand]) if cand.any() else 0
    lh = float(lh) or 12.0
    drop = (
        ((w > lh * 8) & (h < lh * 0.4))                                  # ruled or printed line, underline
        | ((h > lh * 5) & (w < lh * 0.35))                               # page edge, margin line
        | (h > lh * 8)                                                   # finger, shadow, drawing
        # A filled patch (blot, thumb), not pen strokes. The browser version used 0.8 / 0.8 / 0.45 here,
        # which also threw away short letters written with a thick pen (n, m, u, a): they came out white.
        | ((w > lh * 1.2) & (h > lh * 1.2) & (area > 0.6 * w * h))
    )
    if check_edges:
        drop |= (shapes.y1 == height - 1) & (h > lh * 3)                 # a finger coming in from below
    keep &= ~drop
    return lh


# ---------------------------------------------------------------- step 3b: tilt

def estimate_tilt(labels, shapes, letter_height):
    """The tilt of the writing in radians (positive = lines go down to the right)."""
    height, width = labels.shape
    sub = labels[::2, ::2]
    keep_lut = np.concatenate([[False], shapes.keep])
    ys, xs = np.nonzero(keep_lut[sub])
    if len(xs) < 50:
        return 0.0
    ys = ys * 2.0
    xs = xs * 2.0
    binsize = max(2.0, letter_height / 4)
    diag = math.hypot(width, height)
    nbins = int(math.ceil(2 * diag / binsize)) + 1
    best_angle, best_score = 0.0, -1.0
    steps = int(round(2 * MAX_TILT_DEG / TILT_STEP_DEG))
    for k in range(steps + 1):
        deg = -MAX_TILT_DEG + k * TILT_STEP_DEG
        a = math.radians(deg)
        yr = ys * math.cos(a) - xs * math.sin(a) + diag
        counts = np.bincount((yr / binsize).astype(np.int64), minlength=nbins)
        score = float(np.dot(counts, counts)) * (1 - abs(deg) * 0.0005)
        if score > best_score:
            best_score, best_angle = score, a
    return best_angle


def straighten(src, angle):
    """Rotates by -angle so lines tilted by angle become level. Canvas grows to fit; white fill."""
    height, width = src.shape
    c, s = math.cos(angle), math.sin(angle)
    out_w = int(math.ceil(abs(width * c) + abs(height * s)))
    out_h = int(math.ceil(abs(width * s) + abs(height * c)))
    dy = (np.arange(out_h) - out_h / 2)[:, None]
    dx = (np.arange(out_w) - out_w / 2)[None, :]
    sx = dx * c - dy * s + width / 2
    sy = dx * s + dy * c + height / 2
    x0 = np.floor(sx).astype(np.int64)
    y0 = np.floor(sy).astype(np.int64)
    inside = (x0 >= 0) & (y0 >= 0) & (x0 < width - 1) & (y0 < height - 1)
    x0c = np.clip(x0, 0, width - 2)
    y0c = np.clip(y0, 0, height - 2)
    fx = (sx - x0).astype(np.float32)
    fy = (sy - y0).astype(np.float32)
    top = src[y0c, x0c] * (1 - fx) + src[y0c, x0c + 1] * fx
    bottom = src[y0c + 1, x0c] * (1 - fx) + src[y0c + 1, x0c + 1] * fx
    out = top * (1 - fy) + bottom * fy
    return np.where(inside, out, 1.0).astype(np.float32)


# ---------------------------------------------------------------- steps 4-5: lines

class Line:
    __slots__ = ("shapes", "split", "x0", "x1", "top", "bottom", "mid")

    def __init__(self, members, sh):
        self.shapes = list(members)
        self.split = []
        self.update(sh)

    def update(self, sh):
        self.x0 = min(int(sh.x0[i]) for i in self.shapes)
        self.x1 = max(int(sh.x1[i]) for i in self.shapes)
        self.top = _median([int(sh.y0[i]) for i in self.shapes])
        self.bottom = _median([int(sh.y1[i]) for i in self.shapes])
        self.mid = (self.top + self.bottom) / 2


def _band_overlap(a, b):
    lo = min(a.bottom - a.top, b.bottom - b.top) + 1
    overlap = min(a.bottom, b.bottom) - max(a.top, b.top) + 1
    return max(0, overlap) / lo


def _distance_to_band(line, y):
    return line.top - y if y < line.top else (y - line.bottom if y > line.bottom else 0)


def _preference_to_band(line, y):
    # A mark above a band counts as closer than one below (ā, ē, š, the top of a faint capital).
    return (line.top - y) * 0.6 if y < line.top else _distance_to_band(line, y)


def _same_line(sh, a, b, max_gap):
    gap = max(sh.x0[a], sh.x0[b]) - min(sh.x1[a], sh.x1[b])
    if gap > max_gap:
        return False
    if gap < 0 and -gap > 0.5 * min(sh.w(a), sh.w(b)):  # mostly above each other
        return False
    lo = min(sh.h(a), sh.h(b))
    hi = max(sh.h(a), sh.h(b))
    overlap = min(sh.y1[a], sh.y1[b]) - max(sh.y0[a], sh.y0[b]) + 1
    return overlap >= 0.5 * lo and abs(sh.cy(a) - sh.cy(b)) <= 0.5 * hi


def _band_boxes(band_labels, count):
    """Left, right, top and bottom of every detector band (index = label - 1)."""
    ys, xs = np.nonzero(band_labels)
    lab = band_labels[ys, xs] - 1
    x0 = np.full(count, np.iinfo(np.int64).max, dtype=np.int64)
    y0 = x0.copy()
    x1 = np.full(count, -1, dtype=np.int64)
    y1 = x1.copy()
    np.minimum.at(x0, lab, xs)
    np.maximum.at(x1, lab, xs)
    np.minimum.at(y0, lab, ys)
    np.maximum.at(y1, lab, ys)
    return x0, x1, y0, y1


def group_by_bands(sh, lh, labels, band_labels, band_count):
    """
    Steps 4 and 5: the network's bands decide the lines, the ink shapes are given to them.

      * A shape that touches one band belongs to that line.
      * A tall shape that reaches into bands at different heights (a long
        descender touching the next line) is cut between them.
      * Parts of one line that the network found as separate bands (a wide
        gap between words) are joined when they lie at the same height.
      * Shapes that touch no band (diacritics, dots, commas, a faint stroke)
        go to the nearest line, preferring the line below them.
      * Bigger shapes that touch no band and are not near any line (a word the
        network missed) form lines of their own.
    Returns the lines, top line first.
    """
    kept = [i for i in range(len(sh)) if sh.keep[i]]
    if band_count == 0 or not kept:
        return []

    # How many pixels of every shape lie inside every band.
    inside = (labels > 0) & (band_labels > 0)
    pairs = (labels[inside].astype(np.int64) - 1) * band_count + (band_labels[inside].astype(np.int64) - 1)
    counts = np.bincount(pairs, minlength=len(sh) * band_count).reshape(len(sh), band_count)
    bx0, bx1, by0, by1 = _band_boxes(band_labels, band_count)
    band_mid = (by0 + by1) / 2

    members = {}
    split_between = []   # (shape, [bands])
    loose = []
    for i in kept:
        c = counts[i]
        total = int(c.sum())
        if total == 0:
            loose.append(i)
            continue
        strong = [int(b) for b in np.flatnonzero(c >= max(1, 0.2 * total))] or [int(np.argmax(c))]
        mids = band_mid[strong]
        if len(strong) > 1 and mids.max() - mids.min() > lh:
            split_between.append((i, strong))
        else:
            members.setdefault(int(np.argmax(c)), []).append(i)

    line_of_band = {b: Line(m, sh) for b, m in members.items()}
    for i, bands in split_between:
        owners = [line_of_band[b] for b in bands if b in line_of_band]
        if len(owners) >= 2:
            for l in owners:
                l.split.append(i)
        else:
            best = max(bands, key=lambda b: counts[i][b])
            if best in line_of_band:
                line_of_band[best].shapes.append(i)
            else:
                line_of_band[best] = Line([i], sh)
    lines = list(line_of_band.values())
    for l in lines:
        l.update(sh)

    # Parts of one line found as separate bands: join them when they lie at the same height.
    changed = True
    while changed:
        changed = False
        lines.sort(key=lambda l: l.x0)
        for p in range(len(lines)):
            a = lines[p]
            for q in range(p + 1, len(lines)):
                b = lines[q]
                if _band_overlap(a, b) < 0.5:
                    continue
                if min(a.x1, b.x1) - max(a.x0, b.x0) > 0.5 * min(a.x1 - a.x0, b.x1 - b.x0):
                    continue  # mostly above each other: two different lines
                left, right = (a, b) if a.x0 <= b.x0 else (b, a)
                lo_top, hi_bottom = min(a.top, b.top), max(a.bottom, b.bottom)
                if any(
                    c is not a and c is not b and c.x0 >= left.x1 and c.x1 <= right.x0 and lo_top <= c.mid <= hi_bottom
                    for c in lines
                ):
                    continue
                a.shapes.extend(b.shapes)
                a.split.extend(k for k in b.split if k not in a.split)
                a.update(sh)
                del lines[q]
                changed = True
                break
            if changed:
                break

    def home_for(i, limit, limit_above=None):
        """The nearest line for shape i. limit_above: allowed distance when the shape is above the line
        (a hacek or macron can float high over its letter)."""
        best, best_d = None, math.inf
        cx, cy = sh.cx(i), sh.cy(i)
        for l in lines:
            if cx < l.x0 - lh * 2 or cx > l.x1 + lh * 2:
                continue
            allowed = limit_above if (limit_above is not None and cy < l.top) else limit
            if _distance_to_band(l, cy) > allowed:
                continue
            d = _preference_to_band(l, cy)
            if d < best_d:
                best_d, best = d, l
        return best

    def is_small(i):
        # Handwritten diacritics are often bigger than printed ones: up to 0.8 of the letter height.
        return sh.h(i) < lh * 0.8 and sh.w(i) < lh * 1.5

    # The letters already in lines, for finding the letter a mark belongs to.
    letter_ids, letter_line = [], []
    for l in lines:
        for j in l.shapes:
            if not is_small(j):
                letter_ids.append(j)
                letter_line.append(l)
    letter_ids = np.array(letter_ids, dtype=np.int64)

    def letter_home(i):
        """
        The line of the letter that mark i sits right over or under: the nearest letter that overlaps it
        sideways. A hacek or macron goes with the letter below it, a cedilla (ķ, ļ, ņ) with the letter
        above it, even when the lines are packed so tightly that the mark is closer to the other line.
        """
        if len(letter_ids) == 0:
            return None, math.inf
        tol = lh * 0.15
        overlap = (sh.x0[letter_ids] <= sh.x1[i] + tol) & (sh.x1[letter_ids] >= sh.x0[i] - tol)
        if not overlap.any():
            return None, math.inf
        cand = letter_ids[overlap]
        gap_above = sh.y0[cand] - sh.y1[i]          # mark above the letter
        gap_below = sh.y0[i] - sh.y1[cand]          # mark below the letter
        gap = np.where(gap_above >= 0, gap_above, np.where(gap_below >= 0, gap_below, 0))
        ok = np.where(gap_above >= 0, gap_above <= lh * 2.2, gap <= lh * 1.2)
        if not ok.any():
            return None, math.inf
        best = np.flatnonzero(ok)[np.argmin(gap[ok])]
        return letter_line[np.flatnonzero(overlap)[best]], float(gap[best])

    def band_home(i):
        """The line whose letter band is nearest to mark i (periods and commas sit on the baseline)."""
        best, best_d = None, math.inf
        for l in lines:
            if l.x0 - lh <= sh.cx(i) <= l.x1 + lh * 2:
                d = _distance_to_band(l, sh.cy(i))
                if d < best_d:
                    best_d, best = d, l
        return best, best_d

    def mark_home(i):
        """
        A small mark goes to whichever is closer: the letter right over or under it (diacritics), or the
        letter band of a line (a period or comma after the last letter, which has no letter under it).
        """
        by_letter, letter_gap = letter_home(i)
        by_band, band_d = band_home(i)
        if by_letter is not None and (by_band is None or letter_gap < band_d):
            return by_letter
        if by_band is not None and band_d <= lh * 0.6:
            return by_band
        return home_for(i, lh * 1.5, lh * 2.2)

    # Loose shapes: small marks first (punctuation, diacritics, dots), then bigger ones.
    orphans = []
    for i in sorted(loose, key=lambda k: not is_small(k)):
        if is_small(i):
            home = mark_home(i)
        else:
            home = home_for(i, lh * 1.2)
        if home is not None:
            home.shapes.append(i)
        elif not is_small(i):
            orphans.append(i)
    for l in lines:
        l.update(sh)

    # A word the network missed: its shapes form a line of their own.
    if orphans:
        parent = list(range(len(orphans)))

        def find(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k

        max_gap = lh * 2.5
        order = sorted(range(len(orphans)), key=lambda k: sh.x0[orphans[k]])
        for p in range(len(order)):
            a = orphans[order[p]]
            for q in range(p + 1, len(order)):
                b = orphans[order[q]]
                if sh.x0[b] - sh.x1[a] > max_gap:
                    break
                if _same_line(sh, a, b, max_gap):
                    parent[find(order[p])] = find(order[q])
        groups = {}
        for k, m in enumerate(orphans):
            groups.setdefault(find(k), []).append(m)
        lines.extend(Line(m, sh) for m in groups.values())

    return _finish_lines(lines, sh, lh)


def _finish_lines(lines, sh, lh):
    """Drops lines that are only a few specks, then sorts top to bottom (same height: left to right)."""
    if not lines:
        return []

    def ink_of(l):
        return int(sum(int(sh.area[i]) for i in l.shapes))

    typical = _median([ink_of(l) for l in lines])
    kept_lines = []
    for l in lines:
        l.update(sh)
        line_w = l.x1 - l.x0 + 1
        line_tall = max(int(sh.y1[i]) for i in l.shapes) - min(int(sh.y0[i]) for i in l.shapes) + 1
        streak = line_w < lh * 2 and line_tall > lh * 3
        if ink_of(l) >= typical * 0.08 and line_w >= lh and not streak:
            kept_lines.append(l)
    lines = kept_lines
    main = [l for l in lines if ink_of(l) >= typical * 0.3]
    if main:
        left = min(l.x0 for l in main)
        right = max(l.x1 for l in main)
        lines = [l for l in lines if l.x1 > left and l.x0 < right]
    lines.sort(key=lambda l: l.mid)
    ordered = []
    for l in lines:
        k = len(ordered)
        while k > 0:
            prev = ordered[k - 1]
            overlap = min(prev.bottom, l.bottom) - max(prev.top, l.top)
            if overlap > 0.5 * min(prev.bottom - prev.top, l.bottom - l.top) and prev.x0 > l.x0:
                k -= 1
            else:
                break
        ordered.insert(k, l)
    return ordered


# ---------------------------------------------------------------- step 6: crops

def _dilate(mask, r):
    """Grows a boolean mask by r pixels (square), numpy only."""
    if r <= 0:
        return mask
    out = mask.copy()
    h, w = mask.shape
    for _ in range(r):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        grown[1:, 1:] |= out[:-1, :-1]
        grown[1:, :-1] |= out[:-1, 1:]
        grown[:-1, 1:] |= out[1:, :-1]
        grown[:-1, :-1] |= out[1:, 1:]
        out = grown
    return out


def _letter_like_parts(mask, band_top, band_bottom, lh, blocked):
    """
    Connected parts of `mask` (a crop-sized boolean array) that look like
    letters or parts of letters of this line: no bigger than a few letters,
    centred inside the line's letter band (with some room for capitals and
    descenders) and not touching another line's ink. Long thin things (grid
    or ruled lines) and big blobs are left out.
    """
    if not mask.any():
        return mask
    labels, parts = find_shapes(mask)
    w = parts.x1 - parts.x0 + 1
    h = parts.y1 - parts.y0 + 1
    cy = (parts.y0 + parts.y1) / 2
    ok = (h <= lh * 2.5) & (w <= lh * 6) & (cy >= band_top - lh * 0.6) & (cy <= band_bottom + lh * 0.6)
    ok &= ~((w > lh * 4) & (h < lh * 0.3))
    if blocked.any():
        touching = np.unique(labels[blocked & (labels > 0)]) - 1
        ok[touching] = False
    lut = np.concatenate([[False], ok])
    return lut[labels]


def split_into_lines(img, detector):
    """
    The whole splitter: Pillow image in, list of line crops out, top line
    first. Each crop is a uint8 greyscale array (255 = paper, 0 = black ink).
    detector: a line_detector.LineDetector (the network that finds the lines).
    """
    raw = normalize_lighting(to_gray(img))
    height, width = raw.shape
    t = ink_threshold(raw)
    weak_t = min(0.9, t + 0.5 * (1.0 - t))  # faint ink: darker than paper, lighter than the ink threshold

    labels, shapes = find_shapes(raw < t)
    lh = drop_non_text(shapes, width, height)
    keep_lut = np.concatenate([[True], shapes.keep])
    cleaned = np.where(keep_lut[labels], raw, 1.0).astype(np.float32)  # non-writing painted white

    tilt = estimate_tilt(labels, shapes, lh)
    if abs(tilt) > math.radians(0.4):
        raw = straighten(raw, tilt)
        cleaned = straighten(cleaned, tilt)
        height, width = raw.shape
        labels, shapes = find_shapes(cleaned < t)
        lh = drop_non_text(shapes, width, height, check_edges=False)
    # Step 4: the network finds where the lines are, on the cleaned and straightened page.
    band_labels, bands = find_shapes(detector.text_map(cleaned))
    lines = group_by_bands(shapes, lh, labels, band_labels, len(bands))
    # Writing that step 3 threw away (a bold letter counted as a "filled patch", for example).
    dropped_ink = (raw < t) & ~(cleaned < t)

    def owner_rows(shape, y_from, y_to):
        """For a shape cut between lines: which line owns each row y_from..y_to-1 (nearest middle)."""
        owners = [l for l in lines if shape in l.split]
        ys = np.arange(y_from, y_to)[:, None]
        mids = np.array([l.mid for l in owners])[None, :]
        return [owners[k] for k in np.argmin(np.abs(ys - mids), axis=1)]

    crops = []
    for line in lines:
        own = np.array([i + 1 for i in line.shapes], dtype=np.int32)
        members = line.shapes + line.split
        bx0 = min(int(shapes.x0[i]) for i in members)
        bx1 = max(int(shapes.x1[i]) for i in members)
        by0 = min(int(shapes.y0[i]) for i in members)
        by1 = max(int(shapes.y1[i]) for i in members)

        def owned(lab, y_from):
            mask = np.isin(lab, own)
            for s in line.split:
                rows = owner_rows(s, y_from, y_from + lab.shape[0])
                mine = np.array([r is line for r in rows])[:, None]
                mask |= (lab == s + 1) & mine
            return mask

        region = owned(labels[by0:by1 + 1, bx0:bx1 + 1], by0)
        if not region.any():
            continue
        ry, rx = np.nonzero(region)
        y0, y1 = by0 + int(ry.min()), by0 + int(ry.max())
        x0, x1 = bx0 + int(rx.min()), bx0 + int(rx.max())

        # Margin, like the training images.
        line_h = y1 - y0 + 1
        pad_x = round(line_h * 0.3)
        pad_y = round(line_h * 0.25)
        cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        cx1, cy1 = min(width, x1 + 1 + pad_x), min(height, y1 + 1 + pad_y)

        lab = labels[cy0:cy1, cx0:cx1]
        mine = owned(lab, cy0)
        # Other lines' ink (shapes thrown away in step 3 are not "foreign": they are handled below).
        kept_lut = np.concatenate([[False], shapes.keep])
        foreign = _dilate(kept_lut[lab] & ~mine, 1)
        band_top, band_bottom = line.top - cy0, line.bottom - cy0

        keep = _dilate(mine, max(2, int(round(lh * 0.12))))
        faint = (raw[cy0:cy1, cx0:cx1] < weak_t) & ~keep & (lab == 0)
        keep |= _letter_like_parts(faint, band_top, band_bottom, lh, foreign)
        keep |= _letter_like_parts(dropped_ink[cy0:cy1, cx0:cx1], band_top, band_bottom, lh, foreign)
        keep &= ~foreign

        pixels = np.where(keep, raw[cy0:cy1, cx0:cx1], 1.0)
        crops.append(np.clip(np.round(pixels * 255), 0, 255).astype(np.uint8))
    return crops


def crop_to_image(crop):
    """uint8 crop -> Pillow greyscale image (for the model and for saving as PNG)."""
    return Image.fromarray(crop)
