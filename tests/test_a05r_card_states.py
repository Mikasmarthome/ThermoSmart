"""A05-04: static checks of the bundled card (no JavaScript runtime is available here).

An absent hvac_action must not read as "Off"; reported heating/idle/off, demand without a report and
unknown activity are separate states, and every card language has the two new labels. The behaviour
itself still has to be looked at in a browser (see the A05-R report).
"""
from __future__ import annotations

import re
from pathlib import Path

from custom_components.thermosmart.const import CARD_ASSET_VERSION

CARD = (Path(__file__).resolve().parents[1] / "custom_components" / "thermosmart" / "www"
        / "thermosmart-card.js").read_text(encoding="utf-8")


def test_card_and_asset_versions_match_and_moved_past_the_published_1_1_1():
    version = re.search(r"const CARD_VERSION = '([^']+)'", CARD).group(1)
    assert version == CARD_ASSET_VERSION
    assert tuple(int(p) for p in version.split(".")) > (1, 1, 1)


def test_missing_hvac_action_is_not_turned_into_off():
    assert "a.hvac_action || 'off'" not in CARD
    for state in ("demand", "unknown"):
        assert f"stateKey = '{state}'" in CARD and f"  {state}:" in CARD   # logic and colour


def test_demand_is_only_shown_without_a_device_report():
    block = CARD[CARD.index("const reported ="):CARD.index("const raw  =")]
    order = [block.index(f"reported === '{k}'") for k in ("heating", "idle", "off")]
    assert order == sorted(order)
    assert block.index("reported === 'heating'") < block.index("demandActive === true")
    assert "stateKey = 'heating'" not in block.split("demandActive === true")[1]


def test_every_card_language_has_the_new_labels():
    languages = re.findall(r"(?m)^  ([a-z]{2}): \{$", CARD)
    assert len(languages) == 24
    assert len(re.findall(r"(?m)^    demand: '[^']+', unknown: '[^']+',$", CARD)) == 24
