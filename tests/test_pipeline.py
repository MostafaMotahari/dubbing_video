"""End-to-end pipeline test (mocked Gemini calls + real ffmpeg muxing + resume cache)."""

import math
import os
import struct
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

from dubbing_video.config import ChunkScript, DubSegment, DubbingConfig, GlossaryTerm
from dubbing_video.gemini_client import sanitize_proxy_env
from dubbing_video.media import TARGET_SAMPLE_RATE
from dubbing_video.pipeline import run_dubbing_pipeline


def _write_sine_wav(path: Path, duration_sec: float, freq_hz: float = 440.0) -> Path:
    n_samples = int(round(duration_sec * TARGET_SAMPLE_RATE))
    frames = bytearray()
    for i in range(n_samples):
        val = int(12000 * math.sin(2.0 * math.pi * freq_hz * i / TARGET_SAMPLE_RATE))
        frames.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SAMPLE_RATE)
        wf.writeframes(bytes(frames))
    return path


def _make_synthetic_lecture(path: Path, duration_sec: float = 6.0) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c=navy:s=640x360:d={duration_sec}",
            "-f", "lavfi", "-i", "sine=frequency=500:duration=2.0",
            "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=2.0",
            "-f", "lavfi", "-i", "sine=frequency=700:duration=2.0",
            "-filter_complex", "[1:a][2:a][3:a]concat=n=3:v=0:a=1[aout]",
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(path),
        ],
        check=True,
    )
    return path


def test_sanitize_proxy_env(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:10808")
    monkeypatch.setenv("ALL_PROXY", "socks://127.0.0.1:10808")
    monkeypatch.setenv("all_proxy", "socks://127.0.0.1:10808")
    sanitize_proxy_env()
    assert "ALL_PROXY" not in os.environ
    assert "all_proxy" not in os.environ

    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("https_proxy", raising=False)
    monkeypatch.setenv("ALL_PROXY", "socks://127.0.0.1:10808")
    sanitize_proxy_env()
    assert os.environ["ALL_PROXY"] == "socks5://127.0.0.1:10808"


def test_end_to_end_pipeline_and_resume_cache(tmp_path: Path, monkeypatch):
    video = _make_synthetic_lecture(tmp_path / "cs101.mp4", duration_sec=6.0)
    workdir = tmp_path / "work"
    out_video = tmp_path / "cs101.fa.mp4"

    calls = {"upload": 0, "script": 0, "tts": 0, "cleanup": 0}

    monkeypatch.setattr("dubbing_video.pipeline.create_genai_client", lambda api_key=None: SimpleNamespace())

    def fake_upload(client, path):
        calls["upload"] += 1
        return SimpleNamespace(uri="files/fake123", name="files/fake123", mime_type="video/mp4")

    def fake_cleanup(client, name):
        calls["cleanup"] += 1

    def fake_script(client, uploaded_video, chunk_index, total_chunks, chunk_duration_sec, glossary, rolling_summary, config):
        calls["script"] += 1
        return ChunkScript(
            chunk_index=chunk_index,
            lecture_title_fa="مقدمه علوم کامپیوتر",
            chunk_summary="معرفی مفاهیم پایه الگوریتم.",
            new_terms=[GlossaryTerm(english="Algorithm", persian="الگوریتم", notes="گام‌به‌گام")],
            segments=[
                DubSegment(
                    start_sec=0.3,
                    end_sec=2.5,
                    speaker="Professor",
                    source_summary="Defines what an algorithm is.",
                    persian_narration="به زبان ساده، الگوریتم یعنی مجموعه‌ای دقیق از گام‌ها برای حل یک مسئله.",
                ),
                DubSegment(
                    start_sec=3.2,
                    end_sec=5.5,
                    speaker="Student",
                    source_summary="Asks about time complexity.",
                    persian_narration="آیا سرعت اجرای همه الگوریتم‌ها یکسان است؟",
                ),
            ],
        )

    def fake_tts(client, text, voice, style, out_wav, model="gemini-3.8-flash-tts"):
        calls["tts"] += 1
        return _write_sine_wav(out_wav, duration_sec=1.6, freq_hz=440.0)

    monkeypatch.setattr("dubbing_video.pipeline.upload_and_wait", fake_upload)
    monkeypatch.setattr("dubbing_video.pipeline.cleanup_remote_file", fake_cleanup)
    monkeypatch.setattr("dubbing_video.pipeline.generate_chunk_script", fake_script)
    monkeypatch.setattr("dubbing_video.pipeline.synthesize_segment_tts", fake_tts)

    cfg = DubbingConfig(
        input_video=video,
        output_video=out_video,
        workdir=workdir,
        mode="tts",
        course_topic="CS101",
    )

    result1 = run_dubbing_pipeline(cfg)
    assert result1.output_video.exists()
    assert result1.srt_path is not None and result1.srt_path.exists()
    assert result1.notes_path is not None and result1.notes_path.exists()
    assert calls == {"upload": 1, "script": 1, "tts": 2, "cleanup": 1}

    # Second run with the same workdir should resume cleanly with zero Gemini API calls
    result2 = run_dubbing_pipeline(cfg)
    assert result2.output_video.exists()
    assert calls == {"upload": 1, "script": 1, "tts": 2, "cleanup": 1}


def test_live_mode_end_to_end_and_resume_cache(tmp_path: Path, monkeypatch):
    video = _make_synthetic_lecture(tmp_path / "signals.mp4", duration_sec=6.0)
    workdir = tmp_path / "work_live"
    out_video = tmp_path / "signals.fa.mp4"

    # Generate 1.5s of 24kHz PCM audio bytes to return from fake Live session
    wav_tmp = _write_sine_wav(tmp_path / "pcm_src.wav", duration_sec=1.5, freq_hz=440.0)
    with wave.open(str(wav_tmp), "rb") as wf:
        pcm_bytes = wf.readframes(wf.getnframes())

    connect_calls = {"count": 0, "turns": 0}

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def send_realtime_input(self, **kwargs):
            if kwargs.get("activity_end") is not None:
                connect_calls["turns"] += 1

        async def receive(self):
            yield SimpleNamespace(
                server_content=SimpleNamespace(
                    model_turn=SimpleNamespace(
                        parts=[SimpleNamespace(inline_data=SimpleNamespace(data=pcm_bytes))]
                    ),
                    input_transcription=SimpleNamespace(text="Today we study signals."),
                    output_transcription=SimpleNamespace(text="امروز درباره سیگنال‌ها صحبت می‌کنیم."),
                    turn_complete=True,
                )
            )

    class FakeClient:
        def __init__(self):
            self.aio = SimpleNamespace(
                live=SimpleNamespace(connect=self._connect)
            )

        def _connect(self, *, model, config):
            connect_calls["count"] += 1
            return FakeSession()

    monkeypatch.setattr("dubbing_video.gemini_live.create_genai_client", lambda api_key=None: FakeClient())

    cfg = DubbingConfig(
        input_video=video,
        output_video=out_video,
        workdir=workdir,
        mode="live",
        live_model="gemini-4-live",
        course_topic="Signals and Systems",
    )

    res1 = run_dubbing_pipeline(cfg)
    assert res1.output_video.exists()
    assert res1.srt_path is not None and "امروز درباره سیگنال‌ها" in res1.srt_path.read_text(encoding="utf-8")
    assert connect_calls["count"] == 1
    assert connect_calls["turns"] == 2

    # Re-running with the same workdir resumes from cached Live segments with zero WebSocket calls
    res2 = run_dubbing_pipeline(cfg)
    assert res2.output_video.exists()
    assert connect_calls["count"] == 1
    assert connect_calls["turns"] == 2
