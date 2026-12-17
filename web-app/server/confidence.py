"""
Word confidence and the three categories of a recognised word, for the server.

A copy of the working part of latvian_htr/confidence.py, without PyTorch. Every word of a
recognised line gets a confidence (0..1) and falls into one of three categories:

    1 - could not recognise it  -> the user sees UNREADABLE_TEXT ("???") in its place
    2 - not sure                -> the user sees ANOTHER value: the weakest letter is replaced
                                   by the network's second choice for that place (_alternative)
    3 - sure                    -> the word is shown as read
Words of category 1 and 2 have a confidence below CONF_SURE, so the website highlights them
(config.ts uncertainConfidenceThreshold is the same 0.85).

Differences from latvian_htr/confidence.py (only these):
  * Category 1: latvian_htr leaves the word out (site_value = None); the server shows "???"
    in its place, so the user knows a word was there.
  * The letters are scored on the text the server actually shows (the beam search result,
    with or without the language model), not on the network's first choice at every step.
    The two can differ ("Dziiniru" against "Dziniru"), and the highlight has to match the
    shown words. align() finds, for every letter of the text, the step where the network
    read it (CTC forced alignment, Viterbi). If that ever fails, the first choice reading
    of latvian_htr is used, exactly as there (_greedy_chars).
  * The character table is passed in (alphabet_table.py picks it by the checkpoint).
  * Crossed-out word marks are not words: they are left out of the word list (the shown
    text drops them anyway; the training data keeps them).

KEEP IN SYNC with latvian_htr/confidence.py: CONF_UNREADABLE, CONF_SURE, the geometric
mean in read_words and _alternative.
"""

from dataclasses import dataclass

import numpy as np

from alphabet_table import STRIKE_MARK

# confidence below this value        -> category 1 (could not recognise)
CONF_UNREADABLE = 0.40
# confidence from this value and up  -> category 3 (sure); everything in between -> category 2 (not sure)
CONF_SURE = 0.85

CAT_UNREADABLE, CAT_UNSURE, CAT_SURE = 1, 2, 3

# What the user sees in place of a word of category 1.
UNREADABLE_TEXT = "???"


@dataclass
class WordResult:
    raw: str            # the word exactly as the network read it
    confidence: float   # 0..1
    category: int       # 1, 2 or 3
    site_value: str     # what the user sees: "???" for category 1, another value for 2, raw for 3


def classify(confidence):
    if confidence < CONF_UNREADABLE:
        return CAT_UNREADABLE
    if confidence < CONF_SURE:
        return CAT_UNSURE
    return CAT_SURE


def _alternative(word_chars, log_probs, alphabet, space):
    """Another value for an unsure word: the weakest letter is replaced by the second best symbol the network
    saw at the same place (blank and space are not allowed as a replacement). Same as latvian_htr."""
    weakest = min(word_chars, key=lambda c: c[1])
    _ch, _prob, frame, idx = weakest
    scores = log_probs[frame].copy()
    scores[0] = -np.inf
    scores[space] = -np.inf
    scores[idx] = -np.inf
    alt = alphabet[int(scores.argmax())]
    return "".join(alt if c is weakest else c[0] for c in word_chars)


def _greedy_chars(lp, alphabet):
    """latvian_htr's reading: collapse the first choice at every step. One entry per emitted symbol:
    (char, probability, frame of the best step, class index)."""
    best = lp.argmax(axis=1)
    emitted = []
    t = 0
    while t < len(best):
        idx = int(best[t])
        end = t
        while end + 1 < len(best) and best[end + 1] == idx:
            end += 1
        if idx != 0:
            frame = t + int(lp[t:end + 1, idx].argmax())
            emitted.append((alphabet[idx], float(np.exp(lp[frame, idx])), frame, idx))
        t = end + 1
    return emitted


def align(lp, labels):
    """
    CTC forced alignment (Viterbi): the most likely way the network wrote exactly `labels`.
    lp: [T, C] log probabilities; labels: class indexes of the text (no blanks).
    Returns, for every label, (probability, frame): the step inside its stretch where the
    network was most sure of it. None if the text cannot be placed in T steps.
    """
    steps = lp.shape[0]
    n = len(labels)
    if n == 0:
        return []
    ext = np.zeros(2 * n + 1, dtype=np.int64)  # blank, l1, blank, l2, ..., blank
    ext[1::2] = labels
    size = len(ext)
    neg = -np.inf

    # A state may also come from two states back when it is a letter that differs from the letter before it.
    skip = np.zeros(size, dtype=bool)
    skip[3::2] = ext[3::2] != ext[1:-2:2]

    score = np.full(size, neg)
    score[0] = lp[0, ext[0]]
    score[1] = lp[0, ext[1]]
    back = np.zeros((steps, size), dtype=np.int8)  # 0 = stayed, 1 = from s-1, 2 = from s-2
    for t in range(1, steps):
        stay = score
        one = np.concatenate([[neg], score[:-1]])
        two = np.where(skip, np.concatenate([[neg, neg], score[:-2]]), neg)
        choice = np.argmax(np.stack([stay, one, two]), axis=0)
        best = np.choose(choice, [stay, one, two])
        back[t] = choice
        score = best + lp[t, ext]

    end = size - 1 if score[size - 1] >= score[size - 2] else size - 2
    if score[end] == neg:
        return None

    # int(...) everywhere: with NumPy 2, an int minus a numpy int8 stays int8 and overflows above 127.
    state_at = np.empty(steps, dtype=np.int64)
    s = int(end)
    for t in range(steps - 1, -1, -1):
        state_at[t] = s
        s -= int(back[t, s])

    result = []
    for k, idx in enumerate(labels):
        frames = np.nonzero(state_at == 2 * k + 1)[0]
        if len(frames) == 0:
            return None
        frame = int(frames[np.argmax(lp[frames, idx])])
        result.append((float(np.exp(lp[frame, idx])), frame))
    return result


def read_words(log_probs, text, alphabet):
    """
    log_probs: [T, C] log probabilities of ONE line; text: the line exactly as the decoder wrote it
    (crossed-out marks included); alphabet: the checkpoint's character table.
    Returns the words of the line with confidence, category and the value the user sees.
    """
    lp = np.asarray(log_probs, dtype=np.float32)
    index = {c: i for i, c in enumerate(alphabet)}
    space = index[" "]

    labels = [index[c] for c in text if c in index]
    placed = align(lp, labels) if len(labels) == len(text) else None
    if placed is not None:
        chars = [(alphabet[i], p, f, i) for i, (p, f) in zip(labels, placed)]
    else:
        chars = _greedy_chars(lp, alphabet)

    # cut the symbols into words by spaces; crossed-out marks are not part of any word
    words, current = [], []
    for item in chars + [(" ", 1.0, -1, space)]:
        if item[3] == space:
            if current:
                words.append(current)
            current = []
        elif item[0] != STRIKE_MARK:
            current.append(item)

    # confidence of a word = geometric mean of its letters' probabilities (same as latvian_htr)
    results = []
    for word in words:
        raw = "".join(c[0] for c in word)
        conf = float(np.exp(np.mean([np.log(max(c[1], 1e-9)) for c in word])))
        cat = classify(conf)
        if cat == CAT_UNREADABLE:
            site = UNREADABLE_TEXT
        elif cat == CAT_UNSURE:
            site = _alternative(word, lp, alphabet, space)
        else:
            site = raw
        results.append(WordResult(raw, conf, cat, site))
    return results


def site_text(words):
    """The line as the user sees it: category 1 words are "???", category 2 words are replaced."""
    return " ".join(w.site_value for w in words)


def category_percent(words):
    total = max(len(words), 1)
    return {c: 100.0 * sum(w.category == c for w in words) / total for c in (CAT_UNREADABLE, CAT_UNSURE, CAT_SURE)}
