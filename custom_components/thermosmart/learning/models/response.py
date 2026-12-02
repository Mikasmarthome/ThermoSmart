"""First sustained response of a room to heating, shared by HeatRate and OnsetDelay."""
from __future__ import annotations

from typing import Optional, Sequence

# Smallest rise that counts as a response rather than sensor noise (deg C).
RESPONSE_RISE_C = 0.08
# Following points that must stay above the start value.
RESPONSE_CONFIRMATION_POINTS = 2


def first_response_index(
    values: Sequence[float], *, start: Optional[float] = None,
    rise: float = RESPONSE_RISE_C, confirmation_points: int = RESPONSE_CONFIRMATION_POINTS,
) -> Optional[int]:
    """Index of the last point BEFORE the confirmed rise, i.e. where the rise begins.

    A single spike that falls back does not count. ``None`` without a sustained rise."""
    if not values:
        return None
    base = values[0] if start is None else start
    for i, value in enumerate(values):
        if value < base + rise:
            continue
        following = values[i + 1:i + 1 + confirmation_points]
        if len(following) == confirmation_points and all(v > base for v in following):
            return max(0, i - 1)
    return None
