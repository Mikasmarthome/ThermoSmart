"""Scope contract for the onset delay model: its prediction feeds the preheat lead time."""
from __future__ import annotations

from tests.test_learned_state_golden import _cycle, _zone


async def _preheat_with_onset(onset_delay_min: float):
    coord, shadow, clock, _ = await _zone(17.5, learned=True, onset_delay_min=onset_delay_min)
    for _ in range(3):
        await _cycle(coord, clock)
    return shadow.read_onset_delay_safe(), shadow.read_preheat_minutes_safe(17.5, 21.0)


class TestOnsetDelayFeedsPreheat:
    async def test_a_longer_learned_onset_lengthens_the_preheat_lead_time_one_to_one(self):
        (short_onset, _), (short_minutes, _) = await _preheat_with_onset(8.0)
        (long_onset, _), (long_minutes, _) = await _preheat_with_onset(20.0)

        assert (short_onset, long_onset) == (8.0, 20.0)
        assert round(long_minutes - short_minutes, 1) == 12.0
