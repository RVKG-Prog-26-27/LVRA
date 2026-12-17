"""
Word confidence for the web app (numpy only). Copy of the idea in latvian_htr/confidence.py,
but it takes the alphabet as an argument (the server picks it from the checkpoint).

read_words()  greedy CTC reading of one line -> words with confidence 0..1
align()       gives every word of the shown (beam search) text a confidence

A word the greedy reading and the beam search disagree about gets DISAGREE_CONF,
so it is highlighted too.
"""
from difflib import SequenceMatcher

import numpy as np

from alphabet_table import STRIKE_MARK

# KEEP IN SYNC with latvian_htr/confidence.py
CONF_UNREADABLE = 0.40
CONF_SURE = 0.85
DISAGREE_CONF = 0.50


def read_words(log_probs, alphabet):
    """log_probs [T, C] of ONE line -> [(word, confidence)] in reading order."""
    lp = np.asarray(log_probs, dtype=np.float32)
    best = lp.argmax(axis=1)
    space = alphabet.index(" ")
    emitted, t = [], 0
    while t < len(best):
        idx, end = int(best[t]), t
        while end + 1 < len(best) and best[end + 1] == idx:
            end += 1
        if idx != 0:
            frame = t + int(lp[t : end + 1, idx].argmax())
            emitted.append((alphabet[idx], float(np.exp(lp[frame, idx])), idx))
        t = end + 1

    words, current = [], []
    for item in emitted + [(" ", 1.0, space)]:
        if item[2] == space:
            if current:
                words.append(current)
            current = []
        else:
            current.append(item)

    result = []
    for chars in words:
        text = "".join(c[0] for c in chars)
        conf = float(np.exp(np.mean([np.log(max(c[1], 1e-9)) for c in chars])))
        result.append((text, conf))
    return result


def align(shown, greedy):
    """shown: text of the line as the user sees it; greedy: read_words() result.
    Returns [{"text", "confidence"}] for every word of `shown`."""
    words = shown.split()
    # a crossed-out word (STRIKE_MARK) is removed from `shown`, so remove it here too
    pairs = []
    for text, conf in greedy:
        parts = [p for p in text.split(STRIKE_MARK) if p]
        if len(parts) == 1 and parts[0] == text:
            pairs.append((text, conf))
        else:
            pairs.extend((p, conf) for p in parts)
    matcher = SequenceMatcher(None, words, [p[0] for p in pairs], autojunk=False)
    confs = [DISAGREE_CONF] * len(words)
    for tag, a0, a1, b0, _b1 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(a1 - a0):
                confs[a0 + k] = pairs[b0 + k][1]
    return [{"text": w, "confidence": round(c, 3)} for w, c in zip(words, confs)]
