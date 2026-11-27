"""Report processing: cardiac-focused restructuring, truncation, vessel statements.

Implements Supplementary Methods S2.2 (cardiac-focused report restructuring) and
S3.1 (long-report truncation) of the paper.
"""

from __future__ import annotations

import random
import re
from typing import List, Sequence, Tuple

# Cardiac lexicon used for sentence-level filtering (superset of the paper's list).
CARDIAC_LEXICON: Tuple[str, ...] = (
    "heart",
    "cardiac",
    "coronary",
    "myocard",
    "ventricle",
    "atrium",
    "aorta",
    "pericard",
    "stent",
    "stenosis",
    "plaque",
)

FOCUS_PLACEHOLDER = "No cardiac-related description found."
FOCUS_TEMPLATE = "Focus on cardiac findings: {focus} Other (non-cardiac) findings: {other}"

VESSEL_NAMES: Tuple[str, ...] = ("LMCA", "LAD", "LCX", "RCA")

_VESSEL_PREFIX = {
    "LMCA": "Left Main Coronary Artery (LMCA) ",
    "LAD": "Left Anterior Descending Artery (LAD) ",
    "LCX": "Left Circumflex Artery (LCX) ",
    "RCA": "Right Coronary Artery (RCA) ",
}

_ENUM_PREFIX = re.compile(r"^\s*\(?\d{1,3}\)?\s*[\.\)、:：-]\s*")
_SENT_SPLIT = re.compile(r"(?<=[\.\?\!。！？；;])\s*")


def strip_enumeration(sentence: str) -> str:
    """Remove leading numbering such as ``1.`` / ``(2)`` / ``3、``."""
    return _ENUM_PREFIX.sub("", sentence).strip()


def split_sentences(text: str) -> List[str]:
    """Split a report into sentences while preserving order."""
    sentences = [strip_enumeration(s) for s in _SENT_SPLIT.split(text.strip())]
    return [s for s in sentences if s]


def has_cardiac_terms(sentence: str) -> bool:
    low = sentence.lower()
    return any(term in low for term in CARDIAC_LEXICON)


def restructure_cardiac_report(text: str) -> Tuple[str, int]:
    """Split report into cardiac / non-cardiac subsets and apply the fixed template.

    Returns ``(restructured_text, has_cardiac)`` where ``has_cardiac`` is the
    ``c_i`` flag used by the cardiac-aware contrastive weight ``w_i = 1 + c_i``.
    """
    sentences = split_sentences(text)
    cardiac, other = [], []
    for sentence in sentences:
        (cardiac if has_cardiac_terms(sentence) else other).append(sentence)

    if not cardiac:
        cardiac_text = FOCUS_PLACEHOLDER
        has_cardiac = 0
    else:
        cardiac_text = " ".join(cardiac)
        has_cardiac = 1

    other_text = " ".join(other)
    new_text = FOCUS_TEMPLATE.format(focus=cardiac_text, other=other_text).strip()
    return new_text, has_cardiac


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=True))


def truncate_report(text: str, tokenizer, max_tokens: int, rng: random.Random = None) -> str:
    """Keep the leading sentence, then randomly add sentences within the budget.

    This follows the Stage-2 strategy: it preserves the primary diagnostic
    information while exposing different report aspects across training steps.
    """
    rng = rng or random
    if count_tokens(tokenizer, text) <= max_tokens:
        return text

    sentences = [s for s in text.split(".") if s.strip()]
    if not sentences:
        return text

    first = sentences.pop(0)
    selected = [first]
    used = count_tokens(tokenizer, first)
    pool = sentences[:]
    while pool and used < max_tokens:
        sentence = rng.choice(pool)
        pool.remove(sentence)
        length = count_tokens(tokenizer, sentence)
        if used + length <= max_tokens:
            selected.append(sentence)
            used += length

    truncated = ".".join(selected)
    # hard fallback: drop trailing sentences until it fits
    while count_tokens(tokenizer, truncated) > max_tokens and len(selected) > 1:
        selected.pop()
        truncated = ".".join(selected)
    return truncated


def vessel_statement(name: str, label: int) -> str:
    suffix = "is stenosis or plaque" if int(label) == 1 else "is no stenosis or plaque"
    return _VESSEL_PREFIX[name] + suffix


def build_vessel_statements(labels: Sequence[int]) -> List[str]:
    if len(labels) != 4:
        raise ValueError(f"expected 4 vessel labels (LMCA, LAD, LCX, RCA), got {len(labels)}")
    return [vessel_statement(name, label) for name, label in zip(VESSEL_NAMES, labels)]


def reverse_vessel_statements(labels: Sequence[int], n_flip: int = 2, rng: random.Random = None):
    """Build real/unreal vessel statements.

    ``n_flip`` randomly chosen vessels get a statement with the negated label.
    Returns ``(statements, targets)`` where target 1 = real, 0 = unreal.
    """
    rng = rng or random
    labels = [int(x) for x in labels]
    n_flip = max(0, min(n_flip, len(labels)))
    flip_idx = set(rng.sample(range(len(labels)), n_flip)) if n_flip else set()

    statements, targets = [], []
    for idx, label in enumerate(labels):
        if idx in flip_idx:
            statements.append(vessel_statement(VESSEL_NAMES[idx], 1 - label))
            targets.append(0.0)
        else:
            statements.append(vessel_statement(VESSEL_NAMES[idx], label))
            targets.append(1.0)
    return statements, targets
