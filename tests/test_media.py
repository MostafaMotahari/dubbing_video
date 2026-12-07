"""Tests for ffmpeg/ffprobe media utilities and silence-aligned chunking."""

import math
import struct
import subprocess
import wave
from pathlib import Path

from dubbing_video.media import (
    AudioPlacement,
    TARGET_SAMPLE_RATE,
    build_timeline_wav,
    concatenate_wavs,
    detect_silences,
    extract_analysis_chunk,
    extract_jpeg_frames,
    extract_pcm16k,
    measure_wav_duration,
    mux_dubbed_video,
    plan_chunks,
    plan_speech_segments,
    probe_video,
    time_stretch_wav,
)


def _write_sine_wav(path: Path, duration_sec: float, freq_hz: float = 440.0, rate: int = TARGET_SAMPLE_RATE) -> Path:
    n_samples = int(round(duration_sec * rate))
    frames = bytearray()
    for i in range(n_samples):
        val = int(12000 * math.sin(2.0 * math.pi * freq_hz * i / rate))
        frames.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(bytes(frames))
    return path


def _make_synthetic_lecture(path: Path, duration_sec: float = 6.0) -> Path:
    """Create a small synthetic MP4 with a beep, a silent gap in the middle, and another beep."""
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=navy:s=640x360:d={duration_sec}",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=500:duration=2.0",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono:d=2.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=700:duration=2.0",
            "-filter_complex",
            "[1:a][2:a][3:a]concat=n=3:v=0:a=1[aout]",
            "-map",
            "0:v",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )
    return path


def test_plan_chunks_prefers_silence_midpoint():
    silences = [(110.0, 112.0), (295.0, 299.0), (590.0, 594.0)]
    chunks = plan_chunks(duration_sec=720.0, silences=silences, target_sec=300.0, tolerance_sec=60.0)
    assert chunks[0] == (0.0, 297.0)
    assert chunks[1] == (297.0, 592.0)
    assert chunks[2] == (592.0, 720.0)


def test_ffmpeg_media_pipeline_roundtrip(tmp_path: Path):
    video = _make_synthetic_lecture(tmp_path / "lecture.mp4", duration_sec=6.0)
    info = probe_video(video)
    assert 5.7 <= info.duration_sec <= 6.3
    assert info.has_audio
    assert info.width == 640 and info.height == 360

    silences = detect_silences(video, noise_db=-30.0, min_silence_sec=0.5)
    assert len(silences) >= 1

    chunk = extract_analysis_chunk(video, 0.0, 3.0, tmp_path / "chunk.mp4")
    assert chunk.exists() and chunk.stat().st_size > 0

    clip1 = _write_sine_wav(tmp_path / "c1.wav", 1.5, 440.0)
    stretched = time_stretch_wav(clip1, tmp_path / "c1_fast.wav", speed_factor=1.25)
    assert 1.1 <= measure_wav_duration(stretched) <= 1.3

    timeline = build_timeline_wav(
        [AudioPlacement(start_sec=0.5, wav_path=stretched)],
        total_duration_sec=3.0,
        out_wav=tmp_path / "timeline.wav",
    )
    assert abs(measure_wav_duration(timeline) - 3.0) < 0.01

    full_wav = concatenate_wavs([timeline, timeline], tmp_path / "full.wav")
    assert abs(measure_wav_duration(full_wav) - 6.0) < 0.02

    srt = tmp_path / "sub.srt"
    srt.write_text("1\n00:00:00,500 --> 00:00:02,000\nسلام دنیا\n", encoding="utf-8")

    out_mp4 = mux_dubbed_video(
        original_video=video,
        dubbed_wav=full_wav,
        out_video=tmp_path / "out.fa.mp4",
        original_volume=0.05,
        has_original_audio=True,
        srt_path=srt,
    )
    out_info = probe_video(out_mp4)
    assert out_info.has_audio
    assert out_info.width == 640

    pcm = extract_pcm16k(video, 0.0, 2.0)
    assert len(pcm) > 30000
    frames = extract_jpeg_frames(video, [0.5, 3.0])
    assert len(frames) == 2 and all(f[:2] == b"\xff\xd8" for f in frames)


def test_plan_speech_segments_merges_short_pauses_and_splits_long_runs():
    silences = [(4.0, 4.4), (10.0, 12.0), (50.0, 52.0)]
    segs = plan_speech_segments(0.0, 60.0, silences, min_seg_sec=6.0, max_seg_sec=20.0, merge_gap_sec=0.85)
    assert segs[0] == (0.0, 10.0)
    assert all((e - s) <= 22.0 for s, e in segs)
    assert segs[-1][1] == 60.0
