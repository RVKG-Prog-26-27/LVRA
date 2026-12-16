"""
Language-model decoding: CTC beam search + a Latvian character n-gram language model.

Why: the network looks at every letter mostly on its own. A long mark (ā) or a háček (š) is only a few pixels tall,
so the network is often unsure between "a" and "ā". A language model knows which spelling is a real Latvian word
form ("dalībniekus", not "dalibniekus"; "ir jāturpina", not "ir jaturpina") and tips the balance.

How it works:
  * CharNgramLM - counts how often every character follows the previous n-1 characters in Latvian text
    (corpus.txt, the TRAINING labels, optionally a word frequency list). Interpolated Witten-Bell smoothing, so an
    unseen sequence still gets a small probability.
  * decode_beam_search_lm - the usual CTC prefix beam search (see alphabet.decode_beam_search), but every time a
    prefix gets a new character its score also gets alpha * log P_lm(char | previous characters) + beta.
      alpha - weight of the language model (0 = plain beam search; ~0.3-0.8 is typical);
      beta  - bonus per character: compensates the LM penalty, otherwise the decoder starts dropping characters.
    Characters the network finds very unlikely at a step are not tried at all (prune), and steps where the network
    is almost sure of "blank" are passed quickly, so the search is fast enough for evaluation on a CPU.

Build the model once with build_lm.py (it keeps the validation lines out of the LM, otherwise the validation CER
would be too optimistic), then:
    python evaluate.py --checkpoint ... --lm data/lm_char6.json --beam-width 10
    python infer.py --checkpoint ... --image line.png --lm data/lm_char6.json
"""
import json
import math
from collections import defaultdict

from alphabet import IDX_TO_CHAR, NUM_CLASSES

BOS = "\x02"   # "start of line" padding character of the LM (never in the alphabet)


class CharNgramLM:
    """Character n-gram language model with interpolated Witten-Bell smoothing.

    P(c | h) = (C(h c) + N1(h) * P(c | h')) / (C(h) + N1(h))
      C(h c) - how often character c followed the context h;  C(h) - how often h was followed by anything;
      N1(h)  - how many DIFFERENT characters followed h;       h' - h without its first character.
    The shortest context (empty) falls back to a uniform distribution over the vocabulary."""

    def __init__(self, order: int = 6):
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order = order
        # counts[h][c] for every context h of length 0..order-1
        self.counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.vocab: set[str] = set()
        self._cache: dict[tuple[str, str], float] = {}
        self._totals: dict[str, tuple[float, int]] = {}

    # --- training ---
    def add_text(self, text: str, weight: float = 1.0):
        """Count one line of text (weight > 1 counts it several times)."""
        if not text:
            return
        s = BOS * (self.order - 1) + text
        self.vocab.update(text)
        for i in range(self.order - 1, len(s)):
            c = s[i]
            for k in range(self.order):
                self.counts[s[i - k:i]][c] += weight
        self._cache.clear()
        self._totals.clear()

    # --- queries ---
    def _total(self, h: str) -> tuple[float, int]:
        t = self._totals.get(h)
        if t is None:
            d = self.counts.get(h)
            t = (sum(d.values()), len(d)) if d else (0.0, 0)
            self._totals[h] = t
        return t

    def prob(self, c: str, h: str) -> float:
        """P(c | h); h may be any string (only its last order-1 characters are used)."""
        h = h[-(self.order - 1):] if self.order > 1 else ""
        key = (h, c)
        p = self._cache.get(key)
        if p is not None:
            return p
        if h:
            lower = self.prob(c, h[1:])
        else:
            lower = 1.0 / (len(self.vocab) + 1)
        total, distinct = self._total(h)
        if total > 0:
            d = self.counts.get(h)
            p = (d.get(c, 0.0) + distinct * lower) / (total + distinct)
        else:
            p = lower
        self._cache[key] = p
        return p

    def logprob(self, c: str, h: str) -> float:
        return math.log(self.prob(c, h))

    def context(self, prefix_text: str) -> str:
        """The LM context of a decoded prefix: line start padding + the text."""
        return (BOS * (self.order - 1) + prefix_text)[-(self.order - 1):] if self.order > 1 else ""

    def perplexity(self, lines: list[str]) -> float:
        total, n = 0.0, 0
        for text in lines:
            h = BOS * (self.order - 1)
            for c in text:
                total -= self.logprob(c, h)
                h = (h + c)[-(self.order - 1):]
                n += 1
        return math.exp(total / max(n, 1))

    # --- saving ---
    def save(self, path: str):
        data = {"order": self.order, "vocab": "".join(sorted(self.vocab)),
                "counts": {h: dict(d) for h, d in self.counts.items()}}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def load(cls, path: str) -> "CharNgramLM":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        lm = cls(data["order"])
        lm.vocab = set(data["vocab"])
        for h, d in data["counts"].items():
            lm.counts[h] = defaultdict(float, d)
        return lm


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def decode_beam_search_lm(log_probs, lm: CharNgramLM | None = None, alpha: float = 0.5, beta: float = 1.0,
                          beam_width: int = 10, prune: float = -10.0, max_candidates: int = 12,
                          blank_skip: float = 0.999) -> str:
    """CTC prefix beam search with shallow fusion of a character LM.

    log_probs: [T, C] tensor or array of log-probabilities (blank = class 0).
    lm=None or alpha=0 -> an ordinary prefix beam search (beta still rewards length; pass beta=0 for the plain one).
    prune / max_candidates - at every step only characters with log-probability > prune are tried, at most
    max_candidates of them (the most likely ones). blank_skip - a step where P(blank) > blank_skip only keeps the
    prefixes as they are (no new characters): this makes the search several times faster at almost no cost."""
    if hasattr(log_probs, "detach"):
        log_probs = log_probs.detach().float().cpu().numpy()
    if log_probs.ndim != 2:
        raise ValueError(f"decode_beam_search_lm expects a [T, C] array, got shape {tuple(log_probs.shape)}")
    if log_probs.shape[1] > NUM_CLASSES:
        raise ValueError(f"The model has {log_probs.shape[1]} classes, but alphabet.py defines only {NUM_CLASSES}.")
    use_lm = lm is not None and alpha != 0.0
    neg_inf = -math.inf
    log_blank_skip = math.log(blank_skip)

    # beam entry: prefix (tuple of class ids) -> [p_blank, p_nonblank, lm_score (alpha*logP + beta*len), text]
    beams = {(): [0.0, neg_inf, 0.0, ""]}

    def lm_step(text: str, c: int) -> float:
        if not use_lm:
            return beta
        return alpha * lm.logprob(IDX_TO_CHAR[c], lm.context(text)) + beta

    for t in range(log_probs.shape[0]):
        row = log_probs[t]
        p_blank_step = float(row[0])
        if p_blank_step > log_blank_skip:
            for v in beams.values():
                total = _log_add(v[0], v[1])
                v[0], v[1] = total + p_blank_step, neg_inf
            continue

        cand = [c for c in range(1, row.shape[0]) if row[c] > prune]
        if len(cand) > max_candidates:
            cand.sort(key=lambda c: row[c], reverse=True)
            cand = cand[:max_candidates]

        nxt: dict[tuple, list] = {}

        def add(prefix, text, lm_score, pb=neg_inf, pnb=neg_inf):
            e = nxt.get(prefix)
            if e is None:
                nxt[prefix] = [pb, pnb, lm_score, text]
            else:
                e[0] = _log_add(e[0], pb)
                e[1] = _log_add(e[1], pnb)

        for prefix, (pb, pnb, lm_score, text) in beams.items():
            total = _log_add(pb, pnb)
            add(prefix, text, lm_score, pb=total + p_blank_step)
            last = prefix[-1] if prefix else None
            for c in cand:
                p = float(row[c])
                if c == last:
                    add(prefix, text, lm_score, pnb=pnb + p)                  # "aa" without blank -> still "a"
                    if pb > neg_inf:
                        add(prefix + (c,), text + IDX_TO_CHAR[c], lm_score + lm_step(text, c), pnb=pb + p)
                else:
                    add(prefix + (c,), text + IDX_TO_CHAR[c], lm_score + lm_step(text, c), pnb=total + p)

        beams = dict(sorted(nxt.items(), key=lambda kv: _log_add(kv[1][0], kv[1][1]) + kv[1][2],
                            reverse=True)[:beam_width])

    best = max(beams.values(), key=lambda v: _log_add(v[0], v[1]) + v[2])
    return best[3]
