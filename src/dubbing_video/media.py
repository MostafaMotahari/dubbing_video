"""FFmpeg / FFprobe utilities and sample-accurate WAV timeline mixing."""

from __future__ import annotations

import array
import json
import re
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path


TARGET_SAMPLE_RATE = 24000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2  # 16-bit signed little-endian PCM

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")


@dataclass(frozen=True, slots=True)
class VideoInfo:
    """Basic media metadata returned by ffprobe."""

    duration_sec: float
    has_audio: bool
    width: int
    height: int
    video_codec: str


@dataclass(frozen=True, slots=True)
class AudioPlacement:
    """A processed WAV clip positioned at an exact timestamp inside a chunk."""

    start_sec: float
    wav_path: Path


def _run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}"
        )
    return proc


def probe_video(video_path: Path) -> VideoInfo:
    """Inspect video duration, resolution, and audio presence via ffprobe."""
    proc = _run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(video_path),
        ]
    )
    data = json.loads(proc.stdout)
    fmt = data.get("format", {})
    duration = float(fmt.get("duration") or 0.0)
    streams = data.get("streams", [])

    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise ValueError(f"No video stream found in {video_path}")

    if duration <= 0.0:
        duration = float(v_stream.get("duration") or 0.0)
    if duration <= 0.0:
        raise ValueError(f"Could not determine duration for {video_path}")

    return VideoInfo(
        duration_sec=duration,
        has_audio=has_audio,
        width=int(v_stream.get("width") or 0),
        height=int(v_stream.get("height") or 0),
        video_codec=str(v_stream.get("codec_name") or "unknown"),
    )


def detect_silences(
    video_path: Path,
    noise_db: float = -32.0,
    min_silence_sec: float = 0.45,
) -> list[tuple[float, float]]:
    """Detect silence intervals `(start_sec, end_sec)` in a media file."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(video_path),
            "-vn",
            "-af",
            f"silencedetect=noise={noise_db}dB:d={min_silence_sec}",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []

    silences: list[tuple[float, float]] = []
    pending_start: float | None = None
    for line in proc.stderr.splitlines():
        if m_start := _SILENCE_START_RE.search(line):
            pending_start = float(m_start.group(1))
        elif m_end := _SILENCE_END_RE.search(line):
            end = float(m_end.group(1))
            start = pending_start if pending_start is not None else max(0.0, end - min_silence_sec)
            silences.append((start, end))
            pending_start = None
    return silences


def plan_chunks(
    duration_sec: float,
    silences: list[tuple[float, float]],
    target_sec: float = 300.0,
    tolerance_sec: float = 60.0,
) -> list[tuple[float, float]]:
    """Split `[0, duration_sec]` into chunks near `target_sec`, preferring silence midpoints."""
    if duration_sec <= 0.0:
        return []
    if duration_sec <= target_sec + tolerance_sec:
        return [(0.0, duration_sec)]

    chunks: list[tuple[float, float]] = []
    cursor = 0.0
    min_chunk = max(30.0, target_sec - tolerance_sec)

    while duration_sec - cursor > target_sec + tolerance_sec:
        ideal = cursor + target_sec
        lo = cursor + min_chunk
        hi = min(duration_sec - 15.0, cursor + target_sec + tolerance_sec)

        candidates = [
            (0.5 * (s + e), s, e)
            for s, e in silences
            if lo <= 0.5 * (s + e) <= hi
        ]
        if candidates:
            split_at = min(candidates, key=lambda item: abs(item[0] - ideal))[0]
        else:
            split_at = ideal

        chunks.append((round(cursor, 3), round(split_at, 3)))
        cursor = split_at

    if duration_sec - cursor > 0.25:
        chunks.append((round(cursor, 3), round(duration_sec, 3)))
    elif chunks:
        prev_start, _ = chunks[-1]
        chunks[-1] = (prev_start, round(duration_sec, 3))

    return chunks


def plan_speech_segments(
    chunk_start: float,
    chunk_end: float,
    silences: list[tuple[float, float]],
    min_seg_sec: float = 6.0,
    max_seg_sec: float = 20.0,
    merge_gap_sec: float = 0.85,
) -> list[tuple[float, float]]:
    """Group non-silent speech spans inside `[chunk_start, chunk_end]` into 6-20s segments.

    Returns chunk-relative `(start_sec, end_sec)` pairs suitable for Live API dubbing.
    """
    chunk_dur = max(0.0, chunk_end - chunk_start)
    if chunk_dur <= 0.35:
        return []

    rel_silences: list[tuple[float, float]] = []
    for s, e in silences:
        rs = max(0.0, s - chunk_start)
        re_ = min(chunk_dur, e - chunk_start)
        if re_ > rs + 0.05:
            rel_silences.append((rs, re_))
    rel_silences.sort()

    # Invert silences into raw speech islands.
    raw_speech: list[tuple[float, float]] = []
    cursor = 0.0
    for s, e in rel_silences:
        if s - cursor >= 0.35:
            raw_speech.append((cursor, s))
        cursor = max(cursor, e)
    if chunk_dur - cursor >= 0.35:
        raw_speech.append((cursor, chunk_dur))

    if not raw_speech:
        return []

    # Merge short adjacent speech islands across brief pauses up to max_seg_sec.
    merged: list[tuple[float, float]] = [raw_speech[0]]
    for s, e in raw_speech[1:]:
        prev_s, prev_e = merged[-1]
        gap = s - prev_e
        combined_dur = e - prev_s
        if (gap <= merge_gap_sec and combined_dur <= max_seg_sec) or (
            (prev_e - prev_s) < min_seg_sec and gap <= 1.6 and combined_dur <= max_seg_sec + 3.0
        ):
            merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))

    # Split any continuous monologue longer than max_seg_sec into bounded pieces.
    final_segments: list[tuple[float, float]] = []
    for s, e in merged:
        dur = e - s
        if dur <= max_seg_sec + 2.0:
            final_segments.append((round(s, 3), round(e, 3)))
            continue
        n_parts = max(2, int((dur + max_seg_sec - 0.1) // max_seg_sec))
        step = dur / n_parts
        for k in range(n_parts):
            ps = s + k * step
            pe = e if k == n_parts - 1 else s + (k + 1) * step
            final_segments.append((round(ps, 3), round(pe, 3)))

    return final_segments


def extract_pcm16k(input_video: Path, start_sec: float, end_sec: float) -> bytes:
    """Extract raw 16 kHz mono 16-bit signed little-endian PCM bytes for a segment."""
    duration = max(0.1, end_sec - start_sec)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_sec:.3f}",
            "-i",
            str(input_video),
            "-t",
            f"{duration:.3f}",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg PCM extraction failed: {proc.stderr.decode(errors='replace')}")
    return proc.stdout


def extract_jpeg_frames(
    input_video: Path,
    timestamps_sec: list[float],
    max_width: int = 768,
) -> list[bytes]:
    """Extract individual JPEG frames at the requested global video timestamps."""
    frames: list[bytes] = []
    for ts in timestamps_sec:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{max(0.0, ts):.3f}",
                "-i",
                str(input_video),
                "-frames:v",
                "1",
                "-vf",
                f"scale='min({max_width},iw)':-2",
                "-q:v",
                "5",
                "-f",
                "image2",
                "-vcodec",
                "mjpeg",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            frames.append(proc.stdout)
    return frames


def extract_analysis_chunk(
    input_video: Path,
    start_sec: float,
    end_sec: float,
    out_path: Path,
    max_height: int = 720,
    has_audio: bool = True,
) -> Path:
    """Create a compact MP4 chunk for fast Gemini upload (original video stays untouched)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.1, end_sec - start_sec)

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        str(input_video),
        "-t",
        f"{duration:.3f}",
        "-vf",
        f"scale=-2:'min({max_height},ih)'",
        "-r",
        "2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "28",
        "-pix_fmt",
        "yuv420p",
    ]
    if has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "64k", "-ac", "1", "-ar", "16000"])
    else:
        cmd.append("-an")
    cmd.extend(["-movflags", "+faststart", str(out_path)])
    _run_cmd(cmd)
    return out_path


def measure_wav_duration(wav_path: Path) -> float:
    """Return exact duration in seconds of a WAV file."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        if rate <= 0:
            raise ValueError(f"Invalid sample rate {rate} in {wav_path}")
        return frames / float(rate)


def normalize_wav(in_wav: Path, out_wav: Path, sample_rate: int = TARGET_SAMPLE_RATE) -> Path:
    """Ensure WAV is 16-bit mono PCM at `sample_rate`."""
    with wave.open(str(in_wav), "rb") as wf:
        if (
            wf.getnchannels() == TARGET_CHANNELS
            and wf.getsampwidth() == TARGET_SAMPLE_WIDTH
            and wf.getframerate() == sample_rate
        ):
            if in_wav != out_wav:
                out_wav.parent.mkdir(parents=True, exist_ok=True)
                out_wav.write_bytes(in_wav.read_bytes())
            return out_wav

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(in_wav),
            "-ac",
            str(TARGET_CHANNELS),
            "-ar",
            str(sample_rate),
            "-sample_fmt",
            "s16",
            str(out_wav),
        ]
    )
    return out_wav


def _build_atempo_chain(speed_factor: float) -> str:
    """Build an ffmpeg-compatible atempo filter chain (each stage in [0.5, 2.0])."""
    factors: list[float] = []
    remaining = speed_factor
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return ",".join(f"atempo={f:.5f}" for f in factors)


def time_stretch_wav(
    in_wav: Path,
    out_wav: Path,
    speed_factor: float,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path:
    """Change playback speed without altering pitch using ffmpeg's atempo filter."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if abs(speed_factor - 1.0) < 0.015:
        return normalize_wav(in_wav, out_wav, sample_rate=sample_rate)

    chain = _build_atempo_chain(speed_factor)
    _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(in_wav),
            "-filter:a",
            chain,
            "-ac",
            str(TARGET_CHANNELS),
            "-ar",
            str(sample_rate),
            "-sample_fmt",
            "s16",
            str(out_wav),
        ]
    )
    return out_wav


def build_timeline_wav(
    placements: list[AudioPlacement],
    total_duration_sec: float,
    out_wav: Path,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path:
    """Mix positioned WAV clips onto a single exact-duration PCM timeline."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    total_samples = max(1, int(round(total_duration_sec * sample_rate)))
    timeline = array.array("h", [0]) * total_samples
    fade_samples = min(int(0.006 * sample_rate), 144)  # 6ms anti-click fade

    for item in placements:
        norm_path = item.wav_path
        with wave.open(str(norm_path), "rb") as wf:
            if (
                wf.getnchannels() != TARGET_CHANNELS
                or wf.getsampwidth() != TARGET_SAMPLE_WIDTH
                or wf.getframerate() != sample_rate
            ):
                raise ValueError(
                    f"Clip {norm_path} must be {sample_rate}Hz mono 16-bit PCM before mixing."
                )
            raw = wf.readframes(wf.getnframes())

        clip = array.array("h")
        clip.frombytes(raw)
        n = len(clip)
        if n == 0:
            continue

        # Apply brief fade-in / fade-out to eliminate boundary clicks.
        edge = min(fade_samples, n // 2)
        for i in range(edge):
            gain = i / float(edge)
            clip[i] = int(clip[i] * gain)
            clip[n - 1 - i] = int(clip[n - 1 - i] * gain)

        offset = max(0, int(round(item.start_sec * sample_rate)))
        end_idx = min(total_samples, offset + n)
        for idx in range(offset, end_idx):
            mixed = timeline[idx] + clip[idx - offset]
            if mixed > 32767:
                mixed = 32767
            elif mixed < -32768:
                mixed = -32768
            timeline[idx] = mixed

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(TARGET_CHANNELS)
        wf.setsampwidth(TARGET_SAMPLE_WIDTH)
        wf.setframerate(sample_rate)
        wf.writeframes(timeline.tobytes())

    return out_wav


def concatenate_wavs(wav_paths: list[Path], out_wav: Path, sample_rate: int = TARGET_SAMPLE_RATE) -> Path:
    """Concatenate normalized 16-bit mono WAV files seamlessly in order."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as out_wf:
        out_wf.setnchannels(TARGET_CHANNELS)
        out_wf.setsampwidth(TARGET_SAMPLE_WIDTH)
        out_wf.setframerate(sample_rate)
        for path in wav_paths:
            with wave.open(str(path), "rb") as in_wf:
                if (
                    in_wf.getnchannels() != TARGET_CHANNELS
                    or in_wf.getsampwidth() != TARGET_SAMPLE_WIDTH
                    or in_wf.getframerate() != sample_rate
                ):
                    raise ValueError(f"Mismatched WAV format in {path}")
                while chunk := in_wf.readframes(65536):
                    out_wf.writeframes(chunk)
    return out_wav


def mux_dubbed_video(
    original_video: Path,
    dubbed_wav: Path,
    out_video: Path,
    original_volume: float = 0.0,
    has_original_audio: bool = True,
    srt_path: Path | None = None,
) -> Path:
    """Mux original full-resolution video with dubbed Persian audio (and optional SRT)."""
    out_video.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(original_video), "-i", str(dubbed_wav)]

    if srt_path is not None and srt_path.exists():
        cmd.extend(["-i", str(srt_path)])

    use_mix = has_original_audio and original_volume > 0.001
    if use_mix:
        filter_complex = (
            f"[0:a]volume={original_volume:.3f}[orig];"
            "[1:a]volume=1.0[dub];"
            "[orig][dub]amix=inputs=2:duration=longest:normalize=0[aout]"
        )
        cmd.extend(["-filter_complex", filter_complex, "-map", "0:v:0", "-map", "[aout]"])
    else:
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])

    if srt_path is not None and srt_path.exists():
        cmd.extend(["-map", "2:0", "-c:s", "mov_text", "-metadata:s:s:0", "language=fas"])

    cmd.extend(
        [
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-metadata:s:a:0",
            "language=fas",
            "-shortest",
            str(out_video),
        ]
    )
    _run_cmd(cmd)
    return out_video
