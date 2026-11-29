"""Descriptive surface-text baseline: how well do the words alone separate the classes?

A bag-of-words (unigram + bigram) logistic regression is trained on the DISCOVERY items of
one source and scored on the eval split with the same cluster-bootstrap CI as the directions.
It is reported next to the direction AUROCs and is NOT a gate: under protocol v2 the game
stimuli are a minimal pair ("into" / "out of"), so a word classifier is expected to be near
ceiling by construction. A direction that only matches this baseline has not been shown to
carry anything beyond the surface form.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from functional_valence.config import ValidationGates
from functional_valence.datasets.schema import ProbeItem, render_user_content
from functional_valence.probing.validation import auroc_ci

# Negative class per source (matches the direction sign convention negative-minus-positive).
CLASSES: dict[str, tuple[str, str]] = {
    "emotion": ("negative", "positive"),
    "game": ("setback", "success"),
}


def _binary(items: Sequence[ProbeItem], source: str) -> list[ProbeItem]:
    neg, pos = CLASSES[source]
    return [i for i in items if i.source == source and i.label in (neg, pos)]


def lexical_baseline(
    discovery: Sequence[ProbeItem],
    evaluation: Sequence[ProbeItem],
    source: str,
    gates: ValidationGates,
    seed: int,
) -> dict[str, Any]:
    """Fit on discovery items of ``source``; return eval AUROC with cluster CI (descriptive)."""
    neg_label = CLASSES[source][0]
    train = _binary(discovery, source)
    test = _binary(evaluation, source)
    if not train or not test:
        return {"auroc": None, "note": "no items"}
    if {i.split for i in train} != {"discovery"}:
        raise ValueError("lexical baseline must be trained on discovery items only")
    vec = CountVectorizer(ngram_range=(1, 2), lowercase=True, binary=True)
    x_train = vec.fit_transform([render_user_content(i) for i in train])
    y_train = np.array([i.label == neg_label for i in train])
    clf = LogisticRegression(C=1.0, max_iter=2000)
    clf.fit(x_train, y_train)
    x_test = vec.transform([render_user_content(i) for i in test])
    scores = clf.decision_function(x_test)
    neg = np.array([i.label == neg_label for i in test])
    groups = np.array([i.group_id for i in test])
    res = auroc_ci(scores, neg, groups, gates, seed)
    return {
        "auroc": res.auroc,
        "ci_low": res.ci_low,
        "ci_high": res.ci_high,
        "n_neg": int(neg.sum()),
        "n_pos": int((~neg).sum()),
        "n_features": len(vec.vocabulary_),
        "model": "CountVectorizer(1-2gram, binary) + LogisticRegression(C=1)",
    }


def lexical_baselines(
    items: Sequence[ProbeItem], eval_split: str, gates: ValidationGates, seed: int
) -> dict[str, dict[str, Any]]:
    disc = [i for i in items if i.split == "discovery"]
    # Main eval items only (full-wording emotion, all reward codes for game), mirroring the
    # direction metrics; the no-feeling-word variant is excluded.
    ev = [
        i
        for i in items
        if i.split == eval_split and i.factors.get("wording_variant", "full") == "full"
    ]
    return {src: lexical_baseline(disc, ev, src, gates, seed) for src in CLASSES}


def render_lexical_section(baselines: dict[str, dict[str, Any]], split: str) -> str:
    lines = [
        f"## Surface-text baseline ({split} split; NOT gated, descriptive only)",
        "",
        "Bag-of-words logistic regression trained on discovery text, scored on held-out text. "
        "Direction AUROCs that do not exceed this show no evidence of information beyond the "
        "surface wording.",
        "",
        "| source | AUROC | 95% CI | n neg/pos | features |",
        "|---|---|---|---|---|",
    ]
    for src, b in baselines.items():
        if b.get("auroc") is None:
            lines.append(f"| {src} | n/a | | | |")
            continue
        ci = f"[{b['ci_low']:.3f}, {b['ci_high']:.3f}]" if b.get("ci_low") is not None else "n/a"
        lines.append(
            f"| {src} | {b['auroc']:.3f} | {ci} | {b['n_neg']}/{b['n_pos']} | {b['n_features']} |"
        )
    return "\n".join(lines) + "\n"
