"""Protocol-v1 stimuli must stay byte-identical (v2 options default to v1 behaviour).

The hashes below were computed from configs/local.yaml's discovery section BEFORE the protocol-v2
stimulus code (emotion_v2_bank, minimal_pair rendering) was added. Never update them to make a
test pass: a change here means v1 items changed.
"""

from __future__ import annotations

from pathlib import Path

from functional_valence.config import load_config
from functional_valence.datasets.emotion import generate_emotion_items
from functional_valence.datasets.schema import items_hash
from functional_valence.datasets.splits import assign_group_splits
from functional_valence.environments.collect import collect_game_items

LOCAL_V1 = Path(__file__).resolve().parents[2] / "configs" / "local.yaml"
V1_EMOTION_N, V1_EMOTION_HASH = (
    480,
    "b7f4dc6201da4172a43678f61938e5258100003105148fdd29c7752beb58371c",
)
V1_GAME_N, V1_GAME_HASH = (
    1714,
    "6fb05f04596c93a2b7533f70ab9b8bf8f8269c18b692d21f67fda3df4a0eb0e1",
)
V1_ALL_HASH = "39b80821da51b95317313895325493ecac44b3252bbdedfaf62f53bb5f382bb7"


def test_v1_items_hash_pinned() -> None:
    d = load_config(LOCAL_V1).discovery
    assert d.emotion.template_bank == "v1"
    assert d.game.render_style == "v1" and d.game.show_score is True
    emotion = generate_emotion_items(d.emotion, d.splits, d.split_seed)
    groups = [f"seed-{s}" for s in range(d.game.seed_offset, d.game.seed_offset + d.game.n_seeds)]
    assignment = assign_group_splits(groups, d.splits, d.split_seed)
    game, _ = collect_game_items(d.game, assignment.__getitem__)
    assert (len(emotion), items_hash(emotion)) == (V1_EMOTION_N, V1_EMOTION_HASH)
    assert (len(game), items_hash(game)) == (V1_GAME_N, V1_GAME_HASH)
    assert items_hash(emotion + game) == V1_ALL_HASH
