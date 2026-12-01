"""Group-level split assignment and leakage checks.

Splits are assigned to *groups* (emotion templates, game seeds), never to individual items, so
no template or seed can contribute items to more than one split. The same functions are used
for both sources.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from typing import Any, get_args

import numpy as np

from functional_valence.config import SplitFractions
from functional_valence.datasets.schema import ProbeItem, Split
from functional_valence.seeding import derive_seed

SPLITS: tuple[Split, ...] = get_args(Split)  # ("discovery", "validation", "test")
# Factors summarized per split when present on items.
BALANCE_FACTORS: tuple[str, ...] = ("perspective", "arousal", "wording", "topic")


def split_counts(n_groups: int, fractions: SplitFractions) -> dict[Split, int]:
    """Number of groups per split: largest-remainder rounding, every split at least one."""
    if n_groups < len(SPLITS):
        raise ValueError(f"need at least {len(SPLITS)} groups to fill every split, got {n_groups}")
    fracs = [float(getattr(fractions, s)) for s in SPLITS]
    raw = [n_groups * f for f in fracs]
    counts = [int(np.floor(r)) for r in raw]
    remaining = n_groups - sum(counts)
    # Largest fractional remainder first; ties broken by canonical split order.
    order = sorted(range(len(SPLITS)), key=lambda i: (-(raw[i] - counts[i]), i))
    for i in order[:remaining]:
        counts[i] += 1
    # Guarantee at least one group per split by borrowing from the largest split.
    for i in range(len(SPLITS)):
        while counts[i] < 1:
            donor = max(range(len(SPLITS)), key=lambda j: (counts[j], -j))
            counts[donor] -= 1
            counts[i] += 1
    return dict(zip(SPLITS, counts, strict=True))


def assign_group_splits(
    group_ids: Iterable[str], fractions: SplitFractions, seed: int
) -> dict[str, Split]:
    """Deterministically assign each unique group ID to a split.

    IDs are sorted and de-duplicated first, so the result is independent of input order, then
    shuffled with a numpy Generator seeded by ``derive_seed(seed, "splits")``.
    """
    ids = sorted(set(group_ids))
    counts = split_counts(len(ids), fractions)
    rng = np.random.default_rng(derive_seed(seed, "splits"))
    perm = rng.permutation(len(ids))
    shuffled = [ids[int(k)] for k in perm]
    out: dict[str, Split] = {}
    start = 0
    for split in SPLITS:
        for gid in shuffled[start : start + counts[split]]:
            out[gid] = split
        start += counts[split]
    return dict(sorted(out.items()))


def check_no_leakage(items: Sequence[ProbeItem]) -> None:
    """Raise ``ValueError`` on duplicate item IDs, cross-split groups/pairs or broken pairs."""
    errors: list[str] = []
    id_counts = Counter(i.item_id for i in items)
    dups = sorted(k for k, v in id_counts.items() if v > 1)
    if dups:
        errors.append(f"duplicate item_ids: {dups[:5]}")

    group_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    pairs: dict[str, list[ProbeItem]] = defaultdict(list)
    for it in items:
        group_splits[(it.source, it.group_id)].add(it.split)
        if it.pair_id is not None:
            pairs[it.pair_id].append(it)

    leaked = sorted(f"{s}:{g}" for (s, g), sp in group_splits.items() if len(sp) > 1)
    if leaked:
        errors.append(f"groups in more than one split: {leaked[:5]}")

    for pid, members in sorted(pairs.items()):
        splits = {m.split for m in members}
        groups = {(m.source, m.group_id) for m in members}
        labels = sorted(m.label for m in members)
        if len(splits) > 1:
            errors.append(f"pair {pid} spans splits {sorted(splits)}")
        if len(groups) > 1:
            errors.append(f"pair {pid} spans groups {sorted(groups)}")
        if len(members) != 2 or len(set(labels)) != 2:
            errors.append(f"pair {pid} incomplete or malformed: labels={labels}")

    if errors:
        raise ValueError("split leakage check failed: " + "; ".join(errors))


def split_summary(items: Sequence[ProbeItem]) -> dict[str, Any]:
    """Counts per split x source x label, group counts and factor balance per split."""
    summary: dict[str, Any] = {}
    for split in SPLITS:
        sel = [i for i in items if i.split == split]
        by_source: dict[str, dict[str, int]] = {}
        for it in sel:
            by_source.setdefault(it.source, {})
            by_source[it.source][it.label] = by_source[it.source].get(it.label, 0) + 1
        factors: dict[str, dict[str, int]] = {}
        for name in BALANCE_FACTORS:
            vals = Counter(str(i.factors[name]) for i in sel if name in i.factors)
            if vals:
                factors[name] = dict(sorted(vals.items()))
        summary[split] = {
            "n_items": len(sel),
            "n_groups": len({(i.source, i.group_id) for i in sel}),
            "n_pairs": len({i.pair_id for i in sel if i.pair_id is not None}),
            "counts": {k: dict(sorted(v.items())) for k, v in sorted(by_source.items())},
            "factors": factors,
        }
    return summary
