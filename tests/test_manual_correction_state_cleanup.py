"""Stored learning state from versions that still carried manual-correction
bookkeeping loads cleanly and is written back without it.

No producer of manual-correction events exists, so the counters and the episode close reason were always empty. They are
gone from the models; state saved earlier simply has extra keys that are read
past and dropped on the next save.
"""
from __future__ import annotations

from datetime import datetime, timezone

from custom_components.thermosmart.learning.builders.base import (
    BuilderInput,
    ConfounderCode,
    OutcomeReason,
)
from custom_components.thermosmart.learning.contracts import Regime
from custom_components.thermosmart.learning.episode_schemas import (
    ControllerKind,
    EpisodeReason,
    OutcomeEpisode,
    Trajectory,
    TrajectoryPoint,
)
from custom_components.thermosmart.learning.models import OutcomeModel
from custom_components.thermosmart.learning.storage.episode_serialization import (
    deserialize_episode,
    serialize_episode,
)

_VALUES = [18.0, 18.6, 19.2, 19.8, 20.4, 21.0]
_T0 = datetime(2025, 1, 1, 8, 0, 0, tzinfo=timezone.utc)


def _episode() -> OutcomeEpisode:
    points = tuple(TrajectoryPoint(i * 300000, v) for i, v in enumerate(_VALUES))
    return OutcomeEpisode(
        episode_id="e1", learning_zone_id="lz", decision_id="dec_e1",
        episode_schema_version=1, builder_version=1, classifier_version=1,
        start_ts=_T0, end_ts=_T0.replace(minute=20), regime=Regime.ACTIVE_HEATING,
        reliability=0.85, start_temp=18.0, end_temp=21.0, target=21.0,
        comfort_tolerance_at_start=0.5, reason=EpisodeReason.REACHED,
        controller=ControllerKind.THERMOSMART,
        trajectory=Trajectory(points=points, max_points=120))


class TestModelStateFromEarlierVersions:
    def test_outcome_state_with_the_old_counter_loads_and_resaves_clean(self):
        saved = OutcomeModel("lz").serialize_state()
        saved["manual_correction_count"] = 3                      # as written by an earlier version

        model = OutcomeModel("lz")
        model.deserialize_state(saved)

        assert "manual_correction_count" not in model.serialize_state()
        assert not hasattr(model.diagnostics(), "manual_correction_rate")


class TestStoredEpisodeWithRetiredReason:
    def test_old_manual_correction_reason_is_read_as_interrupted_and_resaved(self):
        stored = serialize_episode(_episode())
        stored["reason"] = "manual_correction"                    # as written by an earlier version

        episode = deserialize_episode(stored)

        assert episode is not None
        assert episode.reason is EpisodeReason.INTERRUPTED
        assert serialize_episode(episode)["reason"] == "interrupted"


class TestRetiredNamesAreGone:
    def test_no_manual_correction_reason_or_confounder_remains(self):
        assert not hasattr(EpisodeReason, "MANUAL_CORRECTION")
        assert not hasattr(OutcomeReason, "MANUAL_CORRECTION")
        assert not hasattr(ConfounderCode, "MANUAL_CORRECTION")
        assert "manual_correction" not in BuilderInput.__dataclass_fields__
