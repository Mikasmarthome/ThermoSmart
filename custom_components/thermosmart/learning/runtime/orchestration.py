"""Model orchestration for Learning shadow runtime (pure Python).

Owns the per-zone model instances, applies already-materialised typed update
contexts (eligibility-gated, failure-isolated), collects predictions and calls
the ConfidenceAggregator exactly once per purpose. Never mutates the existing
controller and never calls a service. Concrete models are imported here because
this is the runtime shell layer, not a pure model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from ..confidence import (
    ComponentKind,
    ConfidenceAggregator,
    ConfidenceComponent,
    ConfidenceInput,
    ConfidencePurpose,
    ConfidenceStatus,
    EvidenceDomain,
)
from ..contracts import PredictionType
from ..models import (
    AfterheatModel,
    AfterheatPredictionContext,
    ForecastModel,
    ForecastPredictionContext,
    HeatLossModel,
    HeatLossPredictionContext,
    HeatRateModel,
    HeatRatePredictionContext,
    OnsetDelayModel,
    OnsetDelayPredictionContext,
    OutcomeModel,
    OutcomePredictionContext,
)


def build_zone_models(zone_id: str) -> dict[str, Any]:
    """Instantiate the per-zone model set (all optional models included)."""
    return {
        "heat_rate": HeatRateModel(zone_id),
        "onset_delay": OnsetDelayModel(zone_id),
        "heat_loss": HeatLossModel(zone_id),
        "afterheat": AfterheatModel(zone_id),
        "outcome": OutcomeModel(zone_id),
        "forecast": ForecastModel(zone_id),
    }


_PREDICT_CONTEXT = {
    "heat_rate": HeatRatePredictionContext,
    "onset_delay": OnsetDelayPredictionContext,
    "heat_loss": HeatLossPredictionContext,
    "afterheat": AfterheatPredictionContext,
    "outcome": OutcomePredictionContext,
    "forecast": ForecastPredictionContext,
}

_COMPONENT_KIND = {
    "heat_rate": ComponentKind.HEAT_RATE,
    "onset_delay": ComponentKind.ONSET_DELAY,
    "heat_loss": ComponentKind.HEAT_LOSS,
    "afterheat": ComponentKind.AFTERHEAT,
    "outcome": ComponentKind.OUTCOME,
    "forecast": ComponentKind.FORECAST,
}

_COMPONENT_DOMAINS = {
    "heat_rate": (EvidenceDomain.THERMAL_TRAJECTORY,),
    "onset_delay": (EvidenceDomain.THERMAL_TRAJECTORY,),
    "heat_loss": (EvidenceDomain.THERMAL_TRAJECTORY,),
    "afterheat": (EvidenceDomain.THERMAL_TRAJECTORY,),
    "outcome": (EvidenceDomain.OUTCOME_HISTORY,),
    "forecast": (EvidenceDomain.FORECAST, EvidenceDomain.WEATHER),
}


@dataclass(frozen=True)
class OrchestrationResult:
    predictions: Mapping[PredictionType, Any]
    confidence_results: Mapping[str, Any]
    model_errors: tuple[str, ...]


_RETIRED_MODELS = frozenset({"boost"})


class ModelOrchestrator:
    def __init__(self, zone_id: str, *, models: Optional[Mapping[str, Any]] = None,
                 aggregator: Optional[ConfidenceAggregator] = None) -> None:
        self._zone = zone_id
        self._models = dict(models) if models is not None else build_zone_models(zone_id)
        self._agg = aggregator or ConfidenceAggregator()
        self._errors: list[str] = []
        # Stored state of the retired learned Boost. It is written back unread: nothing is
        # lost on a downgrade and nothing can use it.
        self._retired: dict[str, Any] = {}

    @property
    def models(self) -> Mapping[str, Any]:
        return self._models

    def apply_update(self, model_name: str, episode: Any, context: Any = None) -> Optional[bool]:
        """Eligibility-gated, isolated update for already-materialised evidence."""
        model = self._models.get(model_name)
        if model is None:
            return None
        try:
            res = model.update(episode, context) if context is not None else model.update(episode)
            return bool(res.accepted)
        except Exception as err:  # learning failure must never propagate
            self._errors.append(f"{model_name}:update:{type(err).__name__}")
            return False

    def collect_predictions(self) -> dict[PredictionType, Any]:
        out: dict[PredictionType, Any] = {}
        for name, model in self._models.items():
            ctx_cls = _PREDICT_CONTEXT.get(name)
            try:
                pred = model.predict(ctx_cls() if ctx_cls else None)
            except Exception as err:
                self._errors.append(f"{name}:predict:{type(err).__name__}")
                continue
            out[pred.prediction_type] = pred
        return out

    def collect_confidence_components(
        self, *, now: Optional[str] = None
    ) -> dict[str, ConfidenceComponent]:
        """Collect one ConfidenceComponent per model.

        ``now`` is an already-materialised ISO timestamp from the caller's
        injected Clock (never read here) — forwarded to each model's
        ``confidence(now=...)`` so freshness/staleness can be derived from
        its own ``last_update_ts``. A model's reported ``status`` string
        (e.g. "stale") is mapped onto the real ConfidenceStatus enum here —
        ConfidenceComponent.freshness/reliability need no explicit mapping
        since they already fall back to the contribution's own values.
        """
        comps: dict[str, ConfidenceComponent] = {}
        for name, model in self._models.items():
            try:
                contrib = model.confidence(now=now)
            except Exception as err:
                self._errors.append(f"{name}:confidence:{type(err).__name__}")
                continue
            status = ConfidenceStatus.HEALTHY
            if contrib.status:
                try:
                    status = ConfidenceStatus(contrib.status)
                except ValueError:
                    pass  # unrecognised status string -> keep default HEALTHY
            comps[name] = ConfidenceComponent(
                kind=_COMPONENT_KIND[name], contribution=contrib, status=status,
                evidence_domains=_COMPONENT_DOMAINS[name])
        return comps

    def aggregate(
        self, purposes: Mapping[ConfidencePurpose, tuple[str, ...]], *,
        now: Optional[str] = None,
    ) -> dict[str, Any]:
        """Run the aggregator once per requested purpose from model components."""
        comps = self.collect_confidence_components(now=now)
        results: dict[str, Any] = {}
        for purpose, component_names in purposes.items():
            components = tuple(comps[n] for n in component_names if n in comps)
            try:
                results[purpose.value] = self._agg.aggregate(
                    ConfidenceInput(purpose=purpose, components=components))
            except Exception as err:
                self._errors.append(f"confidence:{purpose.value}:{type(err).__name__}")
        return results

    def run(self, purposes: Optional[Mapping[ConfidencePurpose, tuple[str, ...]]] = None, *,
            now: Optional[str] = None) -> OrchestrationResult:
        self._errors = []
        predictions = self.collect_predictions()
        if purposes is None:
            purposes = {
                ConfidencePurpose.HEAT_RATE: ("heat_rate",),
                ConfidencePurpose.ONSET_DELAY: ("onset_delay",),
                ConfidencePurpose.PREHEAT: ("heat_rate", "heat_loss", "afterheat", "outcome"),
                ConfidencePurpose.AFTERHEAT: ("afterheat",),
                ConfidencePurpose.OUTCOME_QUALITY: ("outcome",),
                ConfidencePurpose.FORECAST: ("forecast",),
            }
        confidence = self.aggregate(purposes, now=now)
        return OrchestrationResult(predictions=predictions, confidence_results=confidence,
                                   model_errors=tuple(self._errors))

    # -- state ----------------------------------------------------------

    def serialize_models(self) -> dict:
        out = dict(self._retired)
        for name, model in self._models.items():
            try:
                out[name] = model.serialize_state()
            except Exception as err:
                self._errors.append(f"{name}:serialize:{type(err).__name__}")
        return out

    def restore_models(self, data: Mapping[str, Any]) -> tuple[str, ...]:
        errors: list[str] = []
        for name, state in data.items():
            model = self._models.get(name)
            if model is None:
                if name in _RETIRED_MODELS:
                    self._retired[name] = state
                continue
            try:
                model.deserialize_state(state)
            except Exception as err:  # isolate a corrupted segment (ENTIRE-model failure)
                errors.append(f"{name}:restore:{type(err).__name__}")
                continue
            # D2-C1a: a successful restore may still have QUARANTINED individual
            # conditioned buckets (fail-closed drop, general learning preserved). Surface
            # that distinctly from a whole-model failure, privacy-safe (reason + count only).
            summary = getattr(model, "restore_quarantine_summary", None)
            if callable(summary):
                try:
                    for reason, count in summary().items():
                        errors.append(f"{name}:quarantine:{reason}:{count}")
                except Exception as err:
                    errors.append(f"{name}:quarantine_summary:{type(err).__name__}")
        return tuple(errors)
