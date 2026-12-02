"""Evidence quality shared by the thermal models that can influence control.

A learned value is a weighted mean of many heating episodes. Three questions decide
whether it may be used, and the mean alone answers none of them:

  * How much does ONE new episode count?  ``MAX_EFFECTIVE_N`` limits the weight of the
    past, so the value keeps following the room instead of freezing after a season.
  * Is the evidence still about today's room?  Old evidence loses weight during a pause
    (``discounted_n``), and control needs several recent episodes from different days
    (``EvidenceHistory.representative``). One fresh episode is not enough.
  * What if episodes keep contradicting the value?  A single outlier is rejected. Several
    consistent ones from different days are a changed room: the value is learned anew
    from them (``with_candidate``) and has to earn its confidence again.

Pure and deterministic. Timestamps are the episodes' own end times; the wall clock is
never read. Restoring malformed or missing history yields an empty one, which makes the
model not applicable (deterministic fallback) without touching its stored value.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Mapping, Optional

from .base import FRESHNESS_GRACE_DAYS, is_finite, median

# Weight of the past in a running mean. Accepted episodes weigh about 0.5-0.7 and a room
# yields one or two recoveries a day, so this remembers roughly the last two to three weeks.
MAX_EFFECTIVE_N = 10.0
# Effective evidence at which confidence counts the evidence as complete.
FULL_EFFECTIVE_N = 8.0

# Same age limit as ``assess_freshness``: evidence older than this is stale.
RECENT_DAYS = 55.0
MIN_RECENT_EPISODES = 3
MIN_RECENT_DAYS = 2
# At least this share of the value's weight must be recent evidence.
MIN_RECENT_SHARE = 1.0 / 3.0
# Half-life of old evidence during a pause in learning, after the freshness grace period.
PAUSE_HALF_LIFE_DAYS = 30.0

# A changed room: this many consistent outliers from this many days, without a single
# episode in between that still matches the old value.
REGIME_MIN_EPISODES = 4
REGIME_MIN_DAYS = 3
REGIME_MAX_AGE_DAYS = 30.0
REGIME_MAX_SPREAD = 0.35
# Outliers are judged against known variation; a very uniform history must not turn an
# ordinary difference (weather, setback depth) into a "severe" one.
OUTLIER_MIN_DISPERSION_SHARE = 0.05

_LOG_CAP = 40
_CANDIDATE_CAP = 8


def _parse(ts: Any) -> Optional[datetime]:
    try:
        value = datetime.fromisoformat(ts)
    except (TypeError, ValueError):
        return None
    return value if value.tzinfo is not None else None


def _age_days(now: datetime, ts: datetime) -> float:
    return (now - ts).total_seconds() / 86400.0


def discounted_n(effective_n: float, last_update_ts: Optional[str], now_ts: Optional[str]) -> float:
    """Weight of existing evidence after a pause since ``last_update_ts``."""
    last, now = _parse(last_update_ts), _parse(now_ts)
    if last is None or now is None:
        return effective_n
    pause = _age_days(now, last) - FRESHNESS_GRACE_DAYS
    return effective_n if pause <= 0 else effective_n * 0.5 ** (pause / PAUSE_HALF_LIFE_DAYS)


def coverage(sample_count: int, full_samples: float, effective_n: float) -> float:
    """How complete the evidence is (0..1); discounted or replaced evidence is incomplete."""
    return max(0.0, min(1.0, sample_count / full_samples, effective_n / FULL_EFFECTIVE_N))


@dataclass(frozen=True)
class Candidate:
    ts: str
    weight: float
    values: tuple[float, ...]        # values[0] is the judged quantity


@dataclass(frozen=True)
class EvidenceHistory:
    """When the accepted episodes happened, plus outliers that may be a changed room."""

    log: tuple[tuple[str, float], ...] = ()
    candidates: tuple[Candidate, ...] = ()
    regime_changes: int = 0

    # -- accepted evidence ----------------------------------------------

    def with_accepted(self, ts: Optional[str], weight: float) -> "EvidenceHistory":
        """An episode matched the learned value: pending contradictions are void."""
        if ts is None:
            return replace(self, candidates=())
        return replace(self, log=(self.log + ((ts, weight),))[-_LOG_CAP:], candidates=())

    def recent(self, now_ts: Optional[str]) -> list[tuple[datetime, float]]:
        now = _parse(now_ts)
        if now is None:
            return []
        out = []
        for ts, weight in self.log:
            when = _parse(ts)
            if when is not None and -1.0 <= _age_days(now, when) <= RECENT_DAYS:
                out.append((when, weight))
        return out

    def representative(self, now_ts: Optional[str], effective_n: float) -> bool:
        """Enough recent, independent evidence for this value to influence control?"""
        recent = self.recent(now_ts)
        if len(recent) < MIN_RECENT_EPISODES:
            return False
        if len({when.date() for when, _ in recent}) < MIN_RECENT_DAYS:
            return False
        return sum(w for _, w in recent) >= MIN_RECENT_SHARE * effective_n

    # -- contradicting evidence -----------------------------------------

    def with_candidate(
        self, ts: Optional[str], weight: float, values: tuple[float, ...],
        current: float, *, abs_tolerance: float,
    ) -> tuple["EvidenceHistory", Optional[tuple[Candidate, ...]]]:
        """Remember an outlier. Returns the candidates once they describe a changed room.

        All of them must lie on the same side of the current value, agree with each other
        and come from different days. The caller then learns the value anew from them."""
        now = _parse(ts)
        if now is None:
            return self, None
        kept = [c for c in self.candidates
                if (when := _parse(c.ts)) is not None
                and 0.0 <= _age_days(now, when) <= REGIME_MAX_AGE_DAYS
                and (c.values[0] > current) == (values[0] > current)]
        kept = (kept + [Candidate(ts, weight, tuple(values))])[-_CANDIDATE_CAP:]
        history = replace(self, candidates=tuple(kept))
        days = {_parse(c.ts).date() for c in kept}
        if len(kept) < REGIME_MIN_EPISODES or len(days) < REGIME_MIN_DAYS:
            return history, None
        judged = [c.values[0] for c in kept]
        mid = median(judged)
        if max(judged) - min(judged) > max(REGIME_MAX_SPREAD * abs(mid), abs_tolerance):
            return history, None
        return history, tuple(kept)

    def after_regime_change(self, confirmed: tuple[Candidate, ...]) -> "EvidenceHistory":
        return EvidenceHistory(log=tuple((c.ts, c.weight) for c in confirmed),
                               regime_changes=self.regime_changes + 1)

    # -- persistence -----------------------------------------------------

    def to_dict(self) -> dict:
        return {"log": [[ts, w] for ts, w in self.log],
                "candidates": [{"ts": c.ts, "w": c.weight, "v": list(c.values)}
                               for c in self.candidates],
                "regime_changes": self.regime_changes}

    @classmethod
    def from_dict(cls, data: Any) -> "EvidenceHistory":
        """Tolerant restore: anything unusable is dropped, never raised."""
        if not isinstance(data, Mapping):
            return cls()

        def num(x: Any, *, positive: bool = False) -> bool:
            try:
                return (not isinstance(x, bool) and is_finite(x) and math.isfinite(float(x))
                        and (x > 0 or not positive))
            except OverflowError:
                return False

        log = []
        for item in data.get("log") if isinstance(data.get("log"), list) else []:
            if (isinstance(item, (list, tuple)) and len(item) == 2
                    and _parse(item[0]) is not None and num(item[1], positive=True)):
                log.append((item[0], min(float(item[1]), 1.0)))
        cands = []
        for c in data.get("candidates") if isinstance(data.get("candidates"), list) else []:
            if (isinstance(c, Mapping) and _parse(c.get("ts")) is not None
                    and num(c.get("w"), positive=True) and isinstance(c.get("v"), list)
                    and c["v"] and all(num(v) for v in c["v"])):
                cands.append(Candidate(c["ts"], min(float(c["w"]), 1.0),
                                       tuple(float(v) for v in c["v"])))
        changes = data.get("regime_changes", 0)
        return cls(log=tuple(log[-_LOG_CAP:]), candidates=tuple(cands[-_CANDIDATE_CAP:]),
                   regime_changes=changes if isinstance(changes, int)
                   and not isinstance(changes, bool) and changes >= 0 else 0)
