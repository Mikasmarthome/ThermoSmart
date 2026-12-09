"""A05-03: the weather forecast has no effect on control; user-facing text must not say otherwise.

The forecast model is dormant: no production code creates a ForecastEvaluationEvent, so its trust stays
at the cold-start value 0.0 and ``1 - (1 - raw) * 0`` removes all suppression. These tests pin that
state (so a future activation has to update the claims deliberately) and the corrected wording.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CC = ROOT / "custom_components" / "thermosmart"


def test_no_production_code_feeds_the_forecast_model():
    offenders = []
    for path in CC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r"ForecastEvaluationEvent\(", text):
            line = text[: m.start()].count("\n") + 1
            before = text.splitlines()[line - 1]
            if not before.lstrip().startswith(("class ", "#")) and "class ForecastEvaluationEvent" not in before:
                offenders.append(f"{path.relative_to(ROOT)}:{line}")
    assert offenders == [], f"the forecast model is fed here: {offenders}; update README/strings first"


def test_readme_does_not_claim_forecast_influence():
    text = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    for claim in ("weather forecasts and presence", "the weather forecast influences",
                  "(and, for pre-heating, the weather forecast)"):
        assert claim not in text
    assert "weather forecasts are not used for control" in text


def test_weather_entity_help_text_does_not_promise_forecasts_in_any_language():
    files = [CC / "strings.json", *sorted((CC / "translations").glob("*.json"))]
    english = json.loads((CC / "strings.json").read_text(encoding="utf-8"))
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert "forecast suppression" not in text.lower(), f.name
    assert "forecasts are not used for control" in json.dumps(english).lower()
    # every language changed its help text (none still carries the old wording)
    old_markers = ("prognose-unterdrückung", "suppression des prévisions", "supresión de pronósticos",
                   "soppressione delle previsioni", "抑制预测", "подавления прогнозов")
    blob = " ".join(f.read_text(encoding="utf-8").lower() for f in files)
    assert not any(m in blob for m in old_markers)
