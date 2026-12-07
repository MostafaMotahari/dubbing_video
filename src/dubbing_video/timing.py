"""Segment timeline alignment and tempo-fitting for natural dubbing."""

from __future__ import annotations

from dataclasses import dataclass

from dubbing_video.config import DubSegment


@dataclass(frozen=True, slots=True)
class PlannedSlot:
    """Resolved timing and speedup factor for one synthesized dubbing segment."""

    index: int
    segment: DubSegment
    start_sec: float
    raw_duration_sec: float
    available_sec: float
    speed_factor: float
    fitted_duration_sec: float
    needs_condense: bool


def fit_segments_to_timeline(
    segments: list[DubSegment],
    raw_durations: list[float],
    chunk_duration_sec: float,
    max_speedup: float = 1.28,
    min_gap_sec: float = 0.12,
    max_shift_sec: float = 0.85,
) -> list[PlannedSlot]:
    """Schedule segments on a chunk timeline without overlapping or rushing speech.

    Strategy:
    - Each segment tries to start at `seg.start_sec` (clamped after the previous clip + gap).
    - If the previous clip pushed slightly past `seg.start_sec`, the next clip may shift up
      to `max_shift_sec` into its own trailing pause before requiring speedup.
    - Available window extends until `next_seg.start_sec - min_gap_sec` (or chunk end),
      giving natural breathing room whenever the lecturer pauses.
    - If `raw_duration > available_sec`, speed up gently up to `max_speedup`.
    - If it still overflows even at `max_speedup`, mark `needs_condense=True` so the
      pipeline can tighten the Persian wording rather than speeding up into chipmunk audio.
    """
    if len(segments) != len(raw_durations):
        raise ValueError("segments and raw_durations must have identical length")

    ordered = sorted(
        enumerate(zip(segments, raw_durations, strict=True)),
        key=lambda item: item[1][0].start_sec,
    )

    plans: list[PlannedSlot] = []
    cursor = 0.0

    for pos, (orig_idx, (seg, raw_dur)) in enumerate(ordered):
        desired_start = max(0.0, min(seg.start_sec, max(0.0, chunk_duration_sec - 0.2)))
        actual_start = max(desired_start, cursor)
        if actual_start - desired_start > max_shift_sec:
            actual_start = desired_start + max_shift_sec
            # Never overlap previous audio if shift was clamped; adjust only if needed
            actual_start = max(actual_start, cursor)

        if pos + 1 < len(ordered):
            next_start = ordered[pos + 1][1][0].start_sec
            # Allow using up to next segment's start (minus small gap),
            # plus a bit of slack if next segment has room to shift.
            hard_end = max(actual_start + 0.5, min(chunk_duration_sec, next_start - min_gap_sec))
        else:
            hard_end = max(actual_start + 0.5, chunk_duration_sec)

        available = max(0.4, hard_end - actual_start)
        if raw_dur <= available:
            speed = 1.0
            fitted = raw_dur
            needs_condense = False
        else:
            needed_speed = raw_dur / available
            if needed_speed <= max_speedup:
                speed = needed_speed
                fitted = available
                needs_condense = False
            else:
                speed = max_speedup
                fitted = raw_dur / max_speedup
                needs_condense = True

        plans.append(
            PlannedSlot(
                index=orig_idx,
                segment=seg,
                start_sec=round(actual_start, 3),
                raw_duration_sec=round(raw_dur, 3),
                available_sec=round(available, 3),
                speed_factor=round(speed, 4),
                fitted_duration_sec=round(fitted, 3),
                needs_condense=needs_condense,
            )
        )
        cursor = actual_start + fitted + min_gap_sec

    plans.sort(key=lambda p: p.index)
    return plans
