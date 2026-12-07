"""Tests for segment timeline alignment and tempo fitting."""

from dubbing_video.config import DubSegment
from dubbing_video.timing import fit_segments_to_timeline


def test_fit_segments_without_speedup_when_within_window():
    segments = [
        DubSegment(start_sec=1.0, end_sec=8.0, source_summary="Intro", persian_narration="سلام"),
        DubSegment(start_sec=10.0, end_sec=18.0, source_summary="Body", persian_narration="ادامه"),
    ]
    plans = fit_segments_to_timeline(segments, [5.0, 6.0], chunk_duration_sec=20.0)

    assert len(plans) == 2
    assert plans[0].start_sec == 1.0
    assert plans[0].speed_factor == 1.0
    assert not plans[0].needs_condense

    assert plans[1].start_sec == 10.0
    assert plans[1].speed_factor == 1.0
    assert not plans[1].needs_condense


def test_fit_segments_applies_gentle_speedup_and_flags_extreme_overflow():
    segments = [
        DubSegment(start_sec=0.0, end_sec=5.0, source_summary="A", persian_narration="متن اول"),
        DubSegment(start_sec=5.0, end_sec=10.0, source_summary="B", persian_narration="متن دوم"),
    ]
    # Seg 0 has ~4.88s available -> 5.8s raw fits at ~1.19x speedup (< 1.28x)
    # Seg 1 has ~5.0s available (assuming shifted) -> 12.0s raw overflows even at 1.28x
    plans = fit_segments_to_timeline(
        segments,
        [5.8, 12.0],
        chunk_duration_sec=10.0,
        max_speedup=1.28,
        min_gap_sec=0.12,
    )

    assert 1.15 <= plans[0].speed_factor <= 1.25
    assert not plans[0].needs_condense

    assert plans[1].speed_factor == 1.28
    assert plans[1].needs_condense
