"""Pure retention-enforcement decisions for Learning episodes.

Operates only on an already-loaded ``EpisodesStore`` payload dict. Performs no
storage I/O itself; the episode persistence layer calls these
pure functions.

Conservative by design, matching the existing pruning style used for
adaptation history (``history_store_schema.py``) and application lifecycle
state (``application_state.py``):

  - An episode with a missing or malformed timestamp is always kept —
    it can never be safely aged out.
  - When ``RetentionPolicy.max_records`` triggers a hard cap, only entries
    with a known, parseable timestamp/sequence are eligible for eviction —
    unknown entries are excluded from eviction, not assumed oldest.
  - Nothing is pruned when a policy has neither ``max_age_days`` nor
    ``max_records`` set.

No HA imports. No control modification. All functions are pure and never
raise; malformed input is handled conservatively (keep, don't crash).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Mapping, Optional

from ..registry import RetentionPolicy


def _parse_iso_utc(value: object) -> Optional[datetime]:
    """Best-effort ISO 8601 parse. None on missing/malformed input."""
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, AttributeError):
        return None


# ── Clock check ───────────────────────────────────────────────────────────────

# Records of this many different days have to agree that a time has been reached before
# anything is deleted for its age.
CLOCK_CONFIRM_DAYS = 7


def confirmed_time(timestamps: Iterable[Optional[datetime]], now_utc: datetime) -> Optional[datetime]:
    """The time to measure an age from, or None when nothing may be deleted for its age.

    The system clock alone is no reason to delete: it can be months ahead, e.g. right after a
    start without a network, and what it stamps then is ahead as well. So the age is measured
    from the newest record on the CLOCK_CONFIRM_DAYS-th newest day, never from later than now.
    A wrong clock has no effect as long as it stamped records on fewer days than that, however
    far it is off. The price is that records live a few days longer, and longer after a break.
    A clock that is behind never makes a record older.
    """
    newest_of_day: dict = {}
    for ts in timestamps:
        if ts is not None:
            day = ts.astimezone(timezone.utc).date()
            newest_of_day[day] = max(ts, newest_of_day.get(day, ts))
    if len(newest_of_day) < CLOCK_CONFIRM_DAYS:
        return None
    day = sorted(newest_of_day, reverse=True)[CLOCK_CONFIRM_DAYS - 1]
    return min(now_utc, newest_of_day[day])


# ── Episode retention ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EpisodeRetentionDecision:
    """Result of evaluating episode retention for one zone's EpisodesStore payload.

    Describes what would be pruned — this object never mutates storage.
    """
    keep_episode_ids: tuple[str, ...]
    delete_episode_ids: tuple[str, ...]
    updated_payload: dict


def _episode_timestamp(entry: object) -> Optional[datetime]:
    """Read an episode's age-reference timestamp: end_ts, falling back to start_ts.

    None when the entry is malformed or carries no parseable timestamp —
    callers must treat that as "conservatively keep".
    """
    if not isinstance(entry, Mapping):
        return None
    return _parse_iso_utc(entry.get("end_ts")) or _parse_iso_utc(entry.get("start_ts"))


def evaluate_episode_retention(
    episodes_payload: Mapping[str, object],
    *,
    policy: RetentionPolicy,
    now_utc: datetime,
) -> EpisodeRetentionDecision:
    """Decide which episodes may be pruned from one zone's EpisodesStore payload.

    Pure function — no storage I/O, no mutation of inputs. Never raises.

    Args:
        episodes_payload: the loaded EpisodesStore "data" payload, expected
            shape ``{"episodes": {episode_id: {..., "end_ts": <iso str>, ...}}}``.
            Each entry is judged solely on its own timestamp — episode_type is
            never inspected, so different episode types (heating / afterheat /
            passive_cooling / window_cooling / outcome) never influence one
            another's retention decision.
        policy: RetentionPolicy. ``max_age_days`` gates eligibility by the
            episode's end_ts (or start_ts fallback). ``max_records`` (if set)
            caps the total episode count, evicting the oldest known timestamp
            first.
        now_utc: reference time for age comparisons (see ``confirmed_time()``).

    Returns:
        EpisodeRetentionDecision. Never raises.
    """
    raw_entries = (
        episodes_payload.get("episodes")
        if isinstance(episodes_payload, Mapping) else None
    )
    if not isinstance(raw_entries, Mapping):
        return EpisodeRetentionDecision(
            keep_episode_ids=(), delete_episode_ids=(),
            updated_payload={"episodes": {}},
        )

    def _is_age_candidate(eid: str) -> bool:
        if policy.max_age_days is None:
            return False
        ts = _episode_timestamp(raw_entries[eid])
        if ts is None:
            return False  # missing/malformed timestamp -> conservative keep
        age_days = (now_utc - ts).total_seconds() / 86400.0
        return age_days > policy.max_age_days

    to_delete: set[str] = {eid for eid in raw_entries if _is_age_candidate(eid)}

    if policy.max_records is not None:
        survivors = [eid for eid in raw_entries if eid not in to_delete]
        if len(survivors) > policy.max_records:
            known_survivors = [
                eid for eid in survivors if _episode_timestamp(raw_entries[eid]) is not None
            ]
            ordered = sorted(
                known_survivors,
                key=lambda eid: _episode_timestamp(raw_entries[eid]),
            )
            overflow = min(len(survivors) - policy.max_records, len(ordered))
            to_delete.update(ordered[:overflow])

    keep_ids = tuple(eid for eid in raw_entries if eid not in to_delete)
    updated_payload = {"episodes": {eid: raw_entries[eid] for eid in keep_ids}}

    return EpisodeRetentionDecision(
        keep_episode_ids=keep_ids,
        delete_episode_ids=tuple(sorted(to_delete)),
        updated_payload=updated_payload,
    )
