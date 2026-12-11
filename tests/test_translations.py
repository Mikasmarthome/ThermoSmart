"""Every shipped language carries every sensor state and keeps the placeholders of English."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from custom_components.thermosmart import sensor

_ROOT = Path(__file__).resolve().parents[1] / "custom_components" / "thermosmart"
_LANGUAGES = sorted(p.stem for p in (_ROOT / "translations").glob("*.json"))


def _flat(node, path=""):
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            out.update(_flat(value, f"{path}.{key}"))
        return out
    return {path: node}


def _load(language):
    return json.loads((_ROOT / "translations" / f"{language}.json").read_text(encoding="utf-8"))


def test_all_languages_are_present():
    assert len(_LANGUAGES) == 24


@pytest.mark.parametrize("language", _LANGUAGES)
def test_every_status_state_is_translated(language):
    states = _load("en")["entity"]["sensor"]["status"]["state"]
    translated = _load(language)["entity"]["sensor"]["status"]["state"]
    assert set(translated) == set(states)
    assert all(isinstance(v, str) and v.strip() for v in translated.values())
    assert translated["heating_demand"] != translated["heating"]


@pytest.mark.parametrize("language", _LANGUAGES)
def test_placeholders_are_preserved(language):
    english, other = _flat(_load("en")), _flat(_load(language))
    for key, text in other.items():
        if key in english and isinstance(text, str):
            assert sorted(re.findall(r"\{\w+\}", text)) == sorted(re.findall(r"\{\w+\}", english[key])), key


def test_the_status_sensor_offers_exactly_the_translated_states():
    options = _load("en")["entity"]["sensor"]["status"]["state"]
    source = Path(sensor.__file__).read_text(encoding="utf-8")
    for state in options:
        assert f'"{state}"' in source, state
