"""Static checks of the bundled card (no JavaScript runtime is available here).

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


def test_card_and_asset_versions_match_and_moved_past_the_published_1_2_0():
    version = re.search(r"const CARD_VERSION = '([^']+)'", CARD).group(1)
    assert version == CARD_ASSET_VERSION
    assert tuple(int(p) for p in version.split(".")) > (1, 2, 0)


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


LEARNING_STATUS_LABELS = {
    "de": "Lernstatus",
    "en": "Learning status",
    "fr": "Statut d'apprentissage",
    "nl": "Leerstatus",
    "it": "Stato di apprendimento",
    "pl": "Status uczenia",
    "sv": "Inlärningsstatus",
    "es": "Estado de aprendizaje",
    "pt": "Estado de aprendizagem",
    "cs": "Stav učení",
    "da": "Læringsstatus",
    "fi": "Oppimisstatus",
    "nb": "Læringsstatus",
    "bg": "Статус на обучение",
    "ca": "Estat d'aprenentatge",
    "el": "Κατάσταση μάθησης",
    "hu": "Tanulási állapot",
    "ro": "Status de învățare",
    "ru": "Статус обучения",
    "sk": "Stav učenia",
    "sl": "Status učenja",
    "tr": "Öğrenme durumu",
    "uk": "Статус навчання",
    "zh": "学习状态",
}


def test_every_card_language_has_the_learning_status_label():
    blocks = re.findall(r"(?ms)^  ([a-z]{2}): \{$(.*?)^  \},$", CARD)
    found = {lang: re.findall(r"\blearning_status: '((?:[^'\\]|\\.)*)'", body) for lang, body in blocks}
    assert {lang: [t.replace("\\'", "'") for t in texts] for lang, texts in found.items()} == {
        lang: [text] for lang, text in LEARNING_STATUS_LABELS.items()}


def test_the_learning_label_does_not_depend_on_the_percentage():
    body = CARD[CARD.index("  _buildConf(d) {"):CARD.index("  _buildSparkline(d) {")]
    assert "<span class=\"conf-lbl\">${tr(this._hass, 'learning_status')}</span>" in body
    assert "<span class=\"conf-pct\">${pct}%</span>" in body
    assert re.findall(r"tr\(this\._hass, '([^']+)'\)", body) == ["learning_status"]
    assert not re.search(r"d\.confidence\s*[<>]", body)


def test_the_former_learning_level_texts_are_gone():
    assert not re.search(r"\b(confident|learning|collecting): '", CARD)
    assert not re.search(r"tr\([^)]*'(confident|learning|collecting)'\)", CARD)
