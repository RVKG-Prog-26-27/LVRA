"""
Data providers for training and evaluation:
- image_to_uint8: THE single place that turns a picture into network input (black-and-white conversion).
- SyntheticHTRDataset: generates fresh synthetic examples on the fly (used by evaluate.py).
- LineFolderDataset: reads ready-made lines from a folder (labels.csv + images): the real scans or a synthetic
  set generated in advance by make_synth_dataset.py. With augment=True every read gives a slightly different
  picture (augment.py); it is meant for the training part of the real data.
- split_real(): splits the real lines into "train" and "validation" parts (the same split in train.py and
  evaluate.py, stable when new lines are added).
- BucketBatchSampler: builds batches from lines of SIMILAR width (bucketing) so the GPU does not compute padding.
- SyntheticBucketStream: alternative mode - endless generation of synthetic lines right inside the workers.
- collate_batch: pads the images of a batch to a common width and prepares the CTC targets.

Speed:
  * images travel as uint8 (4x smaller than float32) and are converted to float on the GPU;
  * the batch width is rounded up to a multiple of PAD_TO - cuDNN then sees few different shapes and
    cudnn.benchmark can cache the fastest algorithm for each of them.
"""
import csv
import os
import random
import re
import zlib

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import Dataset, IterableDataset, Sampler

from alphabet import CHAR_TO_IDX, encode
from augment import TARGET_HEIGHT as _AUG_HEIGHT, augment_line
from synthetic_data import TARGET_HEIGHT, load_words, make_sample

assert _AUG_HEIGHT == TARGET_HEIGHT, "augment.TARGET_HEIGHT must equal synthetic_data.TARGET_HEIGHT"

PAD_TO = 32  # the batch width is rounded up to a multiple of this number

# --- real data: train / validation split ---
DEFAULT_REAL_VAL_FRACTION = 0.1   # share of real lines held out for validation
REAL_SPLIT_BLOCK = 50             # consecutive file numbers are assigned to one part together (see is_real_val)


# --- input preprocessing ---
# "bw":   black-and-white. Colour, paper tint, shadows, grid / ruled lines and noise are removed: only "ink" (255)
#         and "paper" (0) are left, with soft edges. The network does not need to know the colour of the
#         pen or the paper, and this makes real photos look much more like each other and like the synthetic lines.
#         The threshold is RELATIVE to the local peak darkness of the strokes, so thin faint pencil and thick
#         blurry marker both end up with a similar stroke width (see binarize_ink).
# "gray": the old way - grayscale + autocontrast + inversion; the background shades stay in the picture.
# The mode is stored in every checkpoint (see train.py). The web server (web-app/server/htr_numpy.py) has its own
# copy of this step and MUST do exactly the same, otherwise it feeds the network pictures it has never seen.
PREPROCESS_MODE = "bw"

BW_BG_SIZE = 5        # size of the max filter that finds the paper level (on a 4x smaller picture: ~20 px real)
BW_BLANK_INK = 0.2    # if even the darkest 0.5% of pixels are less than 20% darker than the paper: no ink, blank line
BW_EDGE_BLUR = 0.6    # radius of the slight blur of the binary edges

# Local relative threshold (used by binarize_ink):
BW_PEAK_WIN = 41      # window (px, along the width) in which the local peak darkness of the strokes is found
BW_MIN_PEAK = 0.20    # the peak is never taken below this: otherwise faint grid / noise would become "ink"
BW_ABS_MIN = 0.05     # a pixel less than 15% darker than the paper is never ink (grid lines, noise, paper texture)
BW_REL_LOW = 0.25     # below 35% of the local peak: paper
BW_REL_HIGH = 0.60    # above 60% of the local peak: ink; in between: a smooth transition
# If strokes break up: lower BW_ABS_MIN and BW_REL_LOW. If strokes get too fat: raise BW_REL_LOW / BW_REL_HIGH.

# Old absolute-threshold parameters. Not used by binarize_ink any more; kept only because train.py and
# preview_preprocess.py import them (run_config.json / the preview header).
BW_MIN_T = 0.25
BW_MAX_T = 0.70


def _otsu(values01: np.ndarray) -> float:
    """Otsu's threshold (0..1): splits the values in two groups so that the groups differ as much as possible.
    (No longer used by binarize_ink; kept for experiments.)"""
    hist, _ = np.histogram((values01 * 255).astype(np.uint8), bins=256, range=(0, 255))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0.5
    omega = np.cumsum(hist) / total
    mu = np.cumsum(hist * np.arange(256)) / total
    between = (mu[-1] * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
    return float(np.argmax(between)) / 255.0


def _max_x(a: np.ndarray, k: int) -> np.ndarray:
    """Sliding maximum of window k along the width (axis 1) of a 2D array; the edges are repeated."""
    p = np.pad(a, ((0, 0), (k // 2, k // 2)), mode="edge")
    return sliding_window_view(p, k, axis=1).max(axis=-1)


def binarize_ink(img: Image.Image) -> np.ndarray:
    """Pillow image -> uint8 array [H, W]: ink = 255, paper = 0 (soft edges).

    1) the paper level around every pixel is estimated: a max filter removes the dark strokes (they are thinner than
       the filter), a blur smooths the result - so shadows and uneven light are taken into account;
    2) "ink" = how much darker a pixel is than the paper around it (0 = paper, 1 = black);
    3) the LOCAL PEAK of the ink is found for every column (max over the height, then a sliding max along the width
       and a smoothing). The threshold is a share of this peak: below BW_REL_LOW * peak = paper, above
       BW_REL_HIGH * peak = ink, in between a smooth transition. So a thin faint stroke (peak 0.3) is kept whole
       and a thick blurry stroke (peak 0.8) is not blown up by its grey halo. Pixels weaker than BW_ABS_MIN are never
       ink, so faint grid lines and noise do not count.
    Uses only numpy and Pillow (the server has no OpenCV; sliding_window_view needs numpy >= 1.20)."""
    gray = img.convert("L")
    w, h = gray.size
    small = gray.resize((max(1, w // 4), max(1, h // 4)), Image.BOX)           # 16x fewer pixels = fast
    paper = small.filter(ImageFilter.MaxFilter(BW_BG_SIZE)).filter(ImageFilter.GaussianBlur(2))
    paper = np.asarray(paper.resize((w, h), Image.BILINEAR), dtype=np.float32)
    ink = np.clip(1.0 - np.asarray(gray, dtype=np.float32) / np.maximum(paper, 1.0), 0.0, 1.0)
    if np.percentile(ink, 99.5) < BW_BLANK_INK:
        return np.zeros((h, w), dtype=np.uint8)

    # local peak darkness: max over the height, then a sliding max along the width, then smoothing
    peak = _max_x(ink.max(axis=0, keepdims=True), BW_PEAK_WIN)[0]
    ker = np.convolve(np.ones(11), np.ones(11))
    ker = (ker / ker.sum()).astype(np.float32)
    peak = np.convolve(np.pad(peak, len(ker) // 2, mode="edge"), ker, mode="valid")
    peak = np.maximum(peak, BW_MIN_PEAK)[None, :]

    rel = ink / peak
    soft = np.clip((rel - BW_REL_LOW) / (BW_REL_HIGH - BW_REL_LOW), 0.0, 1.0)
    soft[ink < BW_ABS_MIN] = 0.0
    mask = (soft * 255).astype(np.uint8)
    return np.array(Image.fromarray(mask).filter(ImageFilter.GaussianBlur(BW_EDGE_BLUR)))   # a writable copy


def image_to_uint8(img: Image.Image) -> torch.Tensor:
    """Pillow image -> uint8 tensor [1, H, W] where background = 0 and ink ~ 255 (so for the network
    "there is ink" = a big number). THE one place where the picture is prepared for the network; the conversion
    depends on PREPROCESS_MODE (see above)."""
    if PREPROCESS_MODE == "bw":
        arr = binarize_ink(img)
    else:
        # old mode: autocontrast makes a gray / dark background (photos, scans) close to white and the ink close
        # to black; then the brightness is inverted (255 - x).
        arr = 255 - np.asarray(ImageOps.autocontrast(img.convert("L"), cutoff=1), dtype=np.uint8)
    return torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)


def image_to_tensor(img: Image.Image) -> torch.Tensor:
    """Pillow image -> float tensor [1, H, W] with values 0..1 (background 0, ink ~1).
    The same step is used in training and in inference (infer.py, evaluate.py)."""
    return image_to_uint8(img).float() / 255.0


def resize_to_height(img: Image.Image) -> Image.Image:
    """Scale to TARGET_HEIGHT keeping the proportions."""
    w, h = img.size
    new_w = max(1, int(w * (TARGET_HEIGHT / h)))
    return img.resize((new_w, TARGET_HEIGHT), Image.BILINEAR)


def warn_if_preprocess_differs(meta: dict, name: str = "checkpoint"):
    """Prints a warning if the checkpoint was trained with another input preprocessing than the current code uses."""
    saved = (meta or {}).get("preprocess")
    if saved and saved != PREPROCESS_MODE:
        print(f"WARNING: {name} was trained with preprocessing '{saved}', but dataset.PREPROCESS_MODE is "
              f"'{PREPROCESS_MODE}'. The results will be wrong until they match.")


def open_line_image(path: str) -> Image.Image:
    """Opens an image file as a grayscale line of height TARGET_HEIGHT (the single place where this is done:
    training, evaluation and infer.py all use it; the web server mirrors the same steps)."""
    img = Image.open(path).convert("L")
    return img if img.size[1] == TARGET_HEIGHT else resize_to_height(img)


class SyntheticHTRDataset(Dataset):
    """A "warehouse" of artificial examples: every access draws a new one instead of storing old ones."""

    def __init__(self, length: int = 2000, corpus: list[str] | None = None):
        self.length = length
        self.corpus = corpus or load_words()   # a word list (not ready-made lines)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        img, text = make_sample(self.corpus)
        return image_to_tensor(img), text   # a pair (tensor, text)


class LineFolderDataset(Dataset):
    """A folder with ready-made lines: labels.csv (filename,text[,width]) + images.
    The images may be in the subfolder images/ or right next to labels.csv.
    Fits both the real scans and a synthetic set generated in advance (make_synth_dataset.py).

    as_uint8=True  - for training: returns (uint8 tensor, text), as collate_batch expects.
    as_uint8=False - for evaluate.py / infer: (float tensor 0..1, text).
    augment=True   - every read returns a slightly different picture (augment.py); only for training data.
                     Note: the widths() used for bucketing are those of the original pictures (the augmentation
                     changes the width by up to ~20%, which only makes the batches slightly less uniform)."""

    def __init__(self, root: str, as_uint8: bool = False, augment: bool = False, augment_strength: float = 1.0):
        self.root = root
        self.as_uint8 = as_uint8
        self.augment = augment
        self.augment_strength = augment_strength
        self.samples: list[tuple[str, str]] = []
        self._csv_widths: list[int] | None = []
        labels_path = os.path.join(root, "labels.csv")
        if not os.path.exists(labels_path):
            raise FileNotFoundError(f"File not found: {labels_path} (it must have the columns 'filename,text').")
        with open(labels_path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                self.samples.append((row["filename"], row["text"]))
                if self._csv_widths is not None:
                    w = row.get("width")
                    if w:
                        self._csv_widths.append(int(w))
                    else:
                        self._csv_widths = None      # no width column - the widths are read from the files
        self._drop_unknown_chars()
        img_dir = os.path.join(root, "images")
        self.img_dir = img_dir if os.path.isdir(img_dir) else root

    def _drop_unknown_chars(self):
        """Lines with characters that are not in alphabet.py are skipped (otherwise training would crash midway)."""
        keep, bad = [], []
        for k, (fn, text) in enumerate(self.samples):
            unknown = {c for c in text if c not in CHAR_TO_IDX}
            (bad if unknown else keep).append((k, fn, unknown))
        if bad:
            print(f"WARNING: {self.root}: skipped {len(bad)} lines with characters that are not in the alphabet "
                  f"(add them to alphabet.py or fix the labels):")
            for _, fn, unknown in bad[:10]:
                print(f"    {fn}: {''.join(sorted(unknown))!r}")
            ids = [k for k, _, _ in keep]
            self.samples = [self.samples[k] for k in ids]
            if self._csv_widths is not None and self._csv_widths:
                self._csv_widths = [self._csv_widths[k] for k in ids]

    def __len__(self):
        return len(self.samples)
    
    def load(self, idx) -> tuple[Image.Image, str]:
        filename, text = self.samples[idx]
        img = open_line_image(os.path.join(self.img_dir, filename))
        if self.augment:
            base = img
            for _ in range(3):
                img = augment_line(base, self.augment_strength)
                if (binarize_ink(img) > 127).mean() >= 0.01:   # достаточно чернил
                    break
            else:
                img = base                                      # не вышло: оставляем без аугментации
        return img, text

    def widths(self) -> list[int]:
        """Width of every image after scaling to the height TARGET_HEIGHT (needed for bucketing).
        Taken from the width column, otherwise only the file header is read (fast, no decoding)."""
        if self._csv_widths is not None and len(self._csv_widths) == len(self.samples):
            return list(self._csv_widths)
        out = []
        for filename, _ in self.samples:
            with Image.open(os.path.join(self.img_dir, filename)) as im:
                w, h = im.size
            out.append(w if h == TARGET_HEIGHT else max(1, int(w * (TARGET_HEIGHT / h))))
        return out

    def __getitem__(self, idx):
        img, text = self.load(idx)
        return (image_to_uint8(img) if self.as_uint8 else image_to_tensor(img)), text


_UPLOAD_RE = re.compile(r"^(.+)_(\d+)$")   # <prefix>_<number>: lines saved by the web server


def real_split_key(filename: str) -> str:
    """Group of a real line: all lines that must go to the same part (train / validation).
    - web uploads (20261108_161530_k3f9a2_0001.png): the upload prefix, i.e. one upload = one person's photo;
    - numbered files (0001.png): blocks of REAL_SPLIT_BLOCK consecutive numbers (as before);
    - anything else: the file name."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    m = _UPLOAD_RE.match(stem)
    if m:
        return f"upload:{m.group(1)}"
    m = re.search(r"(\d+)$", stem)
    return f"block{int(m.group(1)) // REAL_SPLIT_BLOCK}" if m else stem


def is_real_val(filename: str, fraction: float) -> bool:
    """Does this real line belong to the validation part?

    The decision depends only on the file name, so it does not change when new lines are added to the data set.
    Neighbouring lines usually come from the same page and the same writer, so they must land in the same
    part (see real_split_key); otherwise the validation result would be too optimistic."""
    if fraction <= 0:
        return False
    return zlib.crc32(f"real-split:{real_split_key(filename)}".encode("utf-8")) % 10000 < fraction * 10000


def split_real(dataset: LineFolderDataset, fraction: float) -> tuple[list[int], list[int]]:
    """Indices of (train, validation) lines of a real data set. fraction=0 -> everything is for training."""
    train, val = [], []
    for i, (filename, _) in enumerate(dataset.samples):
        (val if is_real_val(filename, fraction) else train).append(i)
    return train, val


DIACRITIC_LETTERS = set("āčēģīķļņšūžĀČĒĢĪĶĻŅŠŪŽ")   # Latvian letters with a long mark, háček or cedilla


def diacritic_oversample(dataset: "LineFolderDataset", indices: list[int], boost: float,
                         seed: int = 0) -> list[int]:
    """Repeats real lines that are rich in Latvian diacritics (ā č ē ģ ī ķ ļ ņ š ū ž) more often.

    The weight of a line is 1 + boost * d / d_mean, where d is the share of its letters that have a diacritic and
    d_mean is that share over all given lines (the weight is capped at 1 + 3 * boost). Lines without diacritics keep
    weight 1. A fractional weight is a random extra copy (stable for a given seed).
    boost=0 returns the indices unchanged. The result is a list of indices with repetitions: drawing from it
    uniformly (or iterating over it) shows diacritic-rich lines more often."""
    if boost <= 0 or not indices:
        return list(indices)
    shares = []
    for i in indices:
        letters = [c for c in dataset.samples[i][1] if c.isalpha()]
        shares.append(sum(c in DIACRITIC_LETTERS for c in letters) / len(letters) if letters else 0.0)
    mean = sum(shares) / len(shares) or 1.0
    rng = random.Random(seed + 4242)
    out = []
    for i, d in zip(indices, shares):
        w = min(1.0 + boost * d / mean, 1.0 + 3.0 * boost)
        n = int(w) + (1 if rng.random() < w - int(w) else 0)
        out += [i] * n
    return out


class BucketBatchSampler(Sampler):
    """Yields batches of example indices ENDLESSLY, epoch after epoch.

    Every epoch: shuffle all examples, cut them into chunks of batch_size * pool_batches, sort every chunk by
    width and cut it into batches, then shuffle the order of the batches.
    Result: every example exactly once per epoch, but a batch holds lines of almost the same width."""

    def __init__(self, widths: list[int], batch_size: int, pool_batches: int = 50, seed: int = 0):
        self.widths = widths
        self.batch_size = batch_size
        self.pool = batch_size * pool_batches
        self.seed = seed

    def __iter__(self):
        n, bs = len(self.widths), self.batch_size
        epoch = 0
        while True:
            rng = random.Random(self.seed * 100003 + epoch)
            idx = list(range(n))
            rng.shuffle(idx)
            batches = []
            for s in range(0, n, self.pool):
                chunk = sorted(idx[s:s + self.pool], key=self.widths.__getitem__)
                batches += [chunk[i:i + bs] for i in range(0, len(chunk), bs)]
            rng.shuffle(batches)
            yield from batches
            epoch += 1


def collate_batch(batch):
    """
    Merges several examples into one batch. batch - a list of (uint8 image [1, H, W], text).

    Returns:
      images         uint8 [B, 1, H, W_pad]  (background and padding = 0)
      targets        long  [sum of lengths]  - all texts one after another as character numbers (for CTC)
      target_lengths long  [B]
      widths         long  [B]               - the real width of every image BEFORE padding
      texts          list[str]
    """
    imgs, texts = zip(*batch)
    max_w = max(img.shape[-1] for img in imgs)
    max_w = ((max_w + PAD_TO - 1) // PAD_TO) * PAD_TO
    padded = torch.zeros(len(imgs), 1, TARGET_HEIGHT, max_w, dtype=torch.uint8)
    widths = torch.zeros(len(imgs), dtype=torch.long)
    for i, img in enumerate(imgs):
        w = img.shape[-1]
        padded[i, :, :, :w] = img
        widths[i] = w

    # The CTC "correct answers" are prepared here (in the worker), not in the main loop.
    encoded = [encode(t) for t in texts]
    targets = torch.tensor([c for e in encoded for c in e], dtype=torch.long)
    target_lengths = torch.tensor([len(e) for e in encoded], dtype=torch.long)
    return padded, targets, target_lengths, widths, list(texts)


class SyntheticBucketStream(IterableDataset):
    """An endless stream of READY batches for training.

    Every worker keeps a "pool" of pool_size ready examples. To produce a batch it:
      1) tops the pool up to the full size (exactly batch_size new examples per batch - the work is even,
         without pauses);
      2) sorts the pool by width, takes a random example and batch_size neighbours by width;
      3) yields them as one batch.
    A batch holds lines of almost the same width -> almost no padding -> the GPU computes only useful things.

    real: a LineFolderDataset or None; real_indices: which of its lines may be used (None = all of them);
    real_fraction: the share of real examples in the stream.
    """

    def __init__(self, batch_size: int, real: LineFolderDataset | None = None,
                 real_fraction: float = 0.0, pool_batches: int = 16, real_indices: list[int] | None = None):
        self.batch_size = batch_size
        self.real = real
        self.real_indices = list(real_indices) if real_indices is not None else (
            list(range(len(real))) if real is not None else [])
        self.real_fraction = real_fraction if self.real_indices else 0.0
        self.pool_size = batch_size * pool_batches

    def _make(self, words):
        if self.real_fraction and random.random() < self.real_fraction:
            img, text = self.real.load(random.choice(self.real_indices))
        else:
            img, text = make_sample(words)
        return image_to_uint8(img), text

    def __iter__(self):
        # `random` in every DataLoader worker is already seeded differently (base_seed + worker_id), so the
        # workers do not repeat each other, and a run with the same seed is reproducible.
        words = load_words()
        bs = self.batch_size
        pool: list = []
        while True:
            while len(pool) < self.pool_size:
                pool.append(self._make(words))
            pool.sort(key=lambda s: s[0].shape[-1])
            anchor = random.randrange(len(pool))
            start = min(max(0, anchor - bs // 2), len(pool) - bs)
            batch = pool[start:start + bs]
            del pool[start:start + bs]
            yield collate_batch(batch)
