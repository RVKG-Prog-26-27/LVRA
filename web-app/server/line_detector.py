"""
Finds the text lines on a page with a small neural network.

The network is the PaddleOCR text detector PP-OCRv6 det small (about 10 MB),
as the ONNX file that RapidOCR distributes (Apache License 2.0, see
models/MODEL_LICENSE.md). It runs with onnxruntime on the CPU, no PyTorch.

For every pixel the network gives the chance that it lies inside a piece of
text. Pixels above THRESHOLD form "bands": thin strips through the middle of
each text line. segmentation.py then gives every ink shape (letters,
diacritics, dots, commas) to its band, so the network only has to say where
the lines are, not cut out the letters.

The model file is read on first use, like the CRNN in htr_numpy.py, so the
server starts quickly and /api/health can report whether it is in place.
"""

import os
import threading

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "models", "PP-OCRv6_det_small.onnx")

LONG_SIDE = 1280   # the page is scaled so its longer side is this long (multiple of 32)
MIN_SHORT = 320    # but the shorter side never below this
THRESHOLD = 0.3    # "text" when the network is at least this sure (RapidOCR's default)


class LineDetector:
    def __init__(self, model_path=None, threads=None):
        self.model_path = model_path or os.environ.get("LVRA_DETECTOR", DEFAULT_MODEL)
        self.threads = threads or int(os.environ.get("LVRA_DETECTOR_THREADS", "2"))
        self._session = None
        self._input = None
        self._lock = threading.Lock()

    @property
    def found(self):
        return os.path.isfile(self.model_path)

    @property
    def loaded(self):
        return self._session is not None

    def _load(self):
        with self._lock:
            if self._session is not None:
                return
            if not self.found:
                raise FileNotFoundError(self.model_path)
            import onnxruntime as ort  # imported here so the rest of the server works without it

            options = ort.SessionOptions()
            options.intra_op_num_threads = self.threads
            options.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                self.model_path, sess_options=options, providers=["CPUExecutionProvider"]
            )
            self._input = self._session.get_inputs()[0].name

    def text_map(self, page):
        """
        page: float32 [H, W], 0..1, paper = 1 (the cleaned, straightened page from segmentation.py).
        Returns a bool [H, W] map: True where the network sees text.
        """
        self._load()
        height, width = page.shape
        scale = LONG_SIDE / max(height, width)
        scale = max(scale, MIN_SHORT / min(height, width))
        net_w = max(32, int(round(width * scale / 32)) * 32)
        net_h = max(32, int(round(height * scale / 32)) * 32)

        gray = Image.fromarray(np.clip(page * 255, 0, 255).astype(np.uint8))
        small = np.asarray(gray.resize((net_w, net_h), Image.BILINEAR), dtype=np.float32)
        x = (small / 255.0 - 0.5) / 0.5                       # RapidOCR's mean / std for this model
        x = np.repeat(x[None, None], 3, axis=1)               # grey -> 3 equal colour channels

        prob = self._session.run(None, {self._input: x})[0][0, 0]
        mask = Image.fromarray(((prob > THRESHOLD) * 255).astype(np.uint8))
        return np.asarray(mask.resize((width, height), Image.NEAREST)) > 127

