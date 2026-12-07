"""Gemini 4 Live WebSocket dubbing engine for long university lecture videos."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import wave
from pathlib import Path
from typing import Any

from google.genai import types

from dubbing_video.config import ChunkScript, DubSegment, DubbingConfig
from dubbing_video.gemini_client import create_genai_client
from dubbing_video.media import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    TARGET_SAMPLE_WIDTH,
    extract_jpeg_frames,
    extract_pcm16k,
    normalize_wav,
    plan_speech_segments,
)

logger = logging.getLogger("dubbing_video")

PCM_CHUNK_BYTES = 16000  # 0.5s of 16kHz mono 16-bit PCM


def _write_pcm24k_wav(pcm_bytes: bytes, out_wav: Path) -> Path:
    """Write raw 24 kHz mono 16-bit little-endian PCM bytes to a RIFF WAV file."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(TARGET_CHANNELS)
        wf.setsampwidth(TARGET_SAMPLE_WIDTH)
        wf.setframerate(TARGET_SAMPLE_RATE)
        wf.writeframes(pcm_bytes)
    return out_wav


def _build_live_system_prompt(
    config: DubbingConfig,
    rolling_summary: str,
) -> str:
    topic = config.course_topic.strip() or "University Lecture"
    term_rule = (
        "Keep standard English technical terms naturally inside the Persian explanation "
        "(e.g. Gradient Descent, Eigenvalue, API, Pipeline) where Iranian university professors "
        "normally use them—never use stiff literal word-for-word translations."
        if config.keep_english_terms
        else "Prefer clear, standard Iranian academic Persian terminology throughout."
    )
    context_block = f"\nRecent lecture context:\n{rolling_summary}" if rolling_summary else ""
    return (
        f"You are an articulate Iranian university professor dubbing a lecture on '{topic}' "
        "into natural, fluent Iranian academic Persian (فارسی علمی و روان دانشگاهی).\n"
        "For each lecture audio/video clip you receive:\n"
        "1. Understand the full pedagogical idea from BOTH the lecturer's speech and the slides/board "
        "shown in the video frames—do NOT translate word-for-word.\n"
        "2. Explain the concept clearly and naturally in spoken Persian, matching the requested word "
        "budget so the narration fits smoothly in the lecture timing.\n"
        "3. Speak ONLY the Persian narration itself—no greetings, no meta-commentary like "
        "'در این بخش استاد می‌گوید', and no English sentences.\n"
        f"4. {term_rule}"
        f"{context_block}"
    )


def _make_live_config(
    config: DubbingConfig,
    system_prompt: str,
    use_language_code: bool = True,
) -> types.LiveConnectConfig:
    speech_kwargs: dict[str, Any] = {
        "voice_config": types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=config.voice)
        )
    }
    if use_language_code:
        speech_kwargs["language_code"] = "fa-IR"

    kwargs: dict[str, Any] = {
        "response_modalities": [types.Modality.AUDIO],
        "realtime_input_config": types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)
        ),
        "speech_config": types.SpeechConfig(**speech_kwargs),
        "input_audio_transcription": types.AudioTranscriptionConfig(),
        "output_audio_transcription": types.AudioTranscriptionConfig(),
        "system_instruction": types.Content(parts=[types.Part(text=system_prompt)]),
    }
    if config.live_model == "gemini-4-live":
        kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_level=config.live_thinking_level
        )
    return types.LiveConnectConfig(**kwargs)


def _uses_interaction_status(config: DubbingConfig) -> bool:
    if config.live_model == "gemini-3.8-live-extended-thinking":
        return True
    if config.live_model == "gemini-4-live" and config.live_thinking_level != "MINIMAL":
        return True
    return False


async def _receive_live_turn(
    session: Any,
    use_interaction_status: bool,
) -> tuple[bytes, str, str]:
    """Receive all audio PCM bytes plus input/output transcripts for one Live turn."""
    pcm_out = bytearray()
    in_parts: list[str] = []
    out_parts: list[str] = []

    async for response in session.receive():
        sc = getattr(response, "server_content", None)
        if sc is None:
            continue

        if getattr(sc, "model_turn", None) and getattr(sc.model_turn, "parts", None):
            for part in sc.model_turn.parts:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    raw = inline.data
                    if isinstance(raw, str):
                        pcm_out.extend(base64.b64decode(raw))
                    else:
                        pcm_out.extend(raw)

        in_tr = getattr(sc, "input_transcription", None)
        if in_tr and getattr(in_tr, "text", None):
            in_parts.append(in_tr.text)

        out_tr = getattr(sc, "output_transcription", None)
        if out_tr and getattr(out_tr, "text", None):
            out_parts.append(out_tr.text)

        if use_interaction_status:
            status = getattr(sc, "interaction_status", None)
            if status == "IDLE" or (status is None and getattr(sc, "turn_complete", False) is True):
                break
        elif getattr(sc, "turn_complete", False) is True:
            break

    return bytes(pcm_out), "".join(in_parts).strip(), "".join(out_parts).strip()


async def _process_batch_async(
    client: Any,
    input_video: Path,
    chunk_start: float,
    chunk_dir: Path,
    batch: list[tuple[int, float, float]],
    rolling_summary: str,
    config: DubbingConfig,
    use_language_code: bool,
) -> tuple[list[dict[str, Any]], bool]:
    """Process a small batch of segments inside one Gemini Live WebSocket session."""
    system_prompt = _build_live_system_prompt(config, rolling_summary)
    live_cfg = _make_live_config(config, system_prompt, use_language_code=use_language_code)
    use_status = _uses_interaction_status(config)
    results: list[dict[str, Any]] = []

    try:
        session_cm = client.aio.live.connect(model=config.live_model, config=live_cfg)
        async with session_cm as session:
            for seg_idx, rel_start, rel_end in batch:
                seg_dur = max(0.5, rel_end - rel_start)
                g_start = chunk_start + rel_start
                g_end = chunk_start + rel_end
                pad_start = max(0.0, g_start - 0.15)
                pad_end = g_end + 0.15

                pcm_in = extract_pcm16k(input_video, pad_start, pad_end)
                frames: list[bytes] = []
                if config.live_send_video_frames:
                    ts_list = (
                        [g_start + 0.5, g_start + 0.5 * seg_dur]
                        if seg_dur >= 8.0
                        else [g_start + 0.5 * seg_dur]
                    )
                    frames = extract_jpeg_frames(input_video, ts_list)

                target_words = max(6, int(seg_dur * 2.25))
                await session.send_realtime_input(activity_start=types.ActivityStart())
                for frame in frames:
                    await session.send_realtime_input(
                        video=types.Blob(data=frame, mime_type="image/jpeg")
                    )
                for offset in range(0, len(pcm_in), PCM_CHUNK_BYTES):
                    await session.send_realtime_input(
                        audio=types.Blob(
                            data=pcm_in[offset : offset + PCM_CHUNK_BYTES],
                            mime_type="audio/pcm;rate=16000",
                        )
                    )
                await session.send_realtime_input(
                    text=(
                        f"Adapt this {seg_dur:.1f}s lecture segment into natural academic Persian "
                        f"in roughly {target_words} words. Speak only Persian."
                    )
                )
                await session.send_realtime_input(activity_end=types.ActivityEnd())

                pcm_out, in_text, out_text = await _receive_live_turn(session, use_status)
                if not pcm_out:
                    raise RuntimeError(
                        f"{config.live_model} returned empty audio for segment {seg_idx + 1}"
                    )

                raw_wav = chunk_dir / f"seg_{seg_idx:04d}_raw.wav"
                norm_wav = chunk_dir / f"seg_{seg_idx:04d}_norm.wav"
                _write_pcm24k_wav(pcm_out, raw_wav)
                normalize_wav(raw_wav, norm_wav)

                meta = {
                    "seg_idx": seg_idx,
                    "start_sec": rel_start,
                    "end_sec": rel_end,
                    "source_summary": in_text,
                    "persian_narration": out_text or "[دوبله صوتی فارسی]",
                }
                (chunk_dir / f"seg_{seg_idx:04d}_meta.json").write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                results.append(meta)
        return results, use_language_code
    except Exception as exc:
        if use_language_code and "language" in str(exc).lower():
            logger.warning("Retrying %s without explicit language_code...", config.live_model)
            return await _process_batch_async(
                client=client,
                input_video=input_video,
                chunk_start=chunk_start,
                chunk_dir=chunk_dir,
                batch=batch,
                rolling_summary=rolling_summary,
                config=config,
                use_language_code=False,
            )
        raise


async def _dub_chunk_live_async(
    input_video: Path,
    chunk_index: int,
    chunk_start: float,
    chunk_end: float,
    silences: list[tuple[float, float]],
    chunk_dir: Path,
    rolling_summary: str,
    config: DubbingConfig,
) -> tuple[ChunkScript, list[Path]]:
    seg_spans = plan_speech_segments(chunk_start, chunk_end, silences)
    if not seg_spans:
        return ChunkScript(chunk_index=chunk_index, chunk_summary="", segments=[]), []

    client = create_genai_client(api_key=config.api_key)
    use_language_code = True
    metas: dict[int, dict[str, Any]] = {}
    pending: list[tuple[int, float, float]] = []

    for seg_idx, (rs, re_) in enumerate(seg_spans):
        meta_path = chunk_dir / f"seg_{seg_idx:04d}_meta.json"
        norm_wav = chunk_dir / f"seg_{seg_idx:04d}_norm.wav"
        if meta_path.exists() and norm_wav.exists():
            metas[seg_idx] = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            pending.append((seg_idx, rs, re_))

    batch_size = max(1, config.live_batch_segments)
    for b_start in range(0, len(pending), batch_size):
        batch = pending[b_start : b_start + batch_size]
        logger.info(
            "  Live dubbing segments %d-%d of %d via %s...",
            batch[0][0] + 1,
            batch[-1][0] + 1,
            len(seg_spans),
            config.live_model,
        )

        # Retry transient WebSocket disconnects up to 3 times per batch, skipping already-saved segments.
        remaining = list(batch)
        for attempt in range(1, 4):
            try:
                batch_metas, use_language_code = await _process_batch_async(
                    client=client,
                    input_video=input_video,
                    chunk_start=chunk_start,
                    chunk_dir=chunk_dir,
                    batch=remaining,
                    rolling_summary=rolling_summary,
                    config=config,
                    use_language_code=use_language_code,
                )
                for m in batch_metas:
                    metas[m["seg_idx"]] = m
                    if m["source_summary"]:
                        rolling_summary = (rolling_summary + " " + m["source_summary"]).strip()[-900:]
                break
            except Exception as exc:
                remaining = [
                    item
                    for item in remaining
                    if not (
                        (chunk_dir / f"seg_{item[0]:04d}_meta.json").exists()
                        and (chunk_dir / f"seg_{item[0]:04d}_norm.wav").exists()
                    )
                ]
                for item in batch:
                    mp = chunk_dir / f"seg_{item[0]:04d}_meta.json"
                    if item[0] not in metas and mp.exists():
                        metas[item[0]] = json.loads(mp.read_text(encoding="utf-8"))
                if not remaining:
                    break
                if attempt == 3:
                    raise
                logger.warning(
                    "  Live session retry (%d/3) after error: %s",
                    attempt,
                    exc,
                )
                await asyncio.sleep(2.0 * attempt)

    segments: list[DubSegment] = []
    norm_wavs: list[Path] = []
    summary_bits: list[str] = []
    for seg_idx in range(len(seg_spans)):
        m = metas[seg_idx]
        segments.append(
            DubSegment(
                start_sec=float(m["start_sec"]),
                end_sec=float(m["end_sec"]),
                speaker="Professor",
                source_summary=str(m.get("source_summary") or ""),
                persian_narration=str(m.get("persian_narration") or ""),
                delivery_style="live",
            )
        )
        norm_wavs.append(chunk_dir / f"seg_{seg_idx:04d}_norm.wav")
        if m.get("source_summary"):
            summary_bits.append(str(m["source_summary"]))

    chunk_summary = " ".join(summary_bits).strip()
    if len(chunk_summary) > 600:
        chunk_summary = chunk_summary[:597] + "..."

    script = ChunkScript(
        chunk_index=chunk_index,
        chunk_summary=chunk_summary,
        segments=segments,
    )
    return script, norm_wavs


def dub_chunk_with_live(
    input_video: Path,
    chunk_index: int,
    chunk_start: float,
    chunk_end: float,
    silences: list[tuple[float, float]],
    chunk_dir: Path,
    rolling_summary: str,
    config: DubbingConfig,
) -> tuple[ChunkScript, list[Path]]:
    """Synchronously dub one video chunk using Gemini 4 Live over WebSockets."""
    return asyncio.run(
        _dub_chunk_live_async(
            input_video=input_video,
            chunk_index=chunk_index,
            chunk_start=chunk_start,
            chunk_end=chunk_end,
            silences=silences,
            chunk_dir=chunk_dir,
            rolling_summary=rolling_summary,
            config=config,
        )
    )


async def _condense_segment_live_async(
    text_fa: str,
    current_sec: float,
    target_sec: float,
    out_raw_wav: Path,
    out_norm_wav: Path,
    config: DubbingConfig,
) -> str:
    client = create_genai_client(api_key=config.api_key)
    ratio = max(0.45, min(0.88, target_sec / max(0.5, current_sec)))
    target_words = max(4, int(len(text_fa.split()) * ratio * 0.9))
    live_cfg = _make_live_config(
        config,
        system_prompt=(
            "You are an Iranian university lecturer. Re-speak the provided Persian explanation "
            "more concisely while preserving its core academic meaning."
        ),
        use_language_code=False,
    )
    use_status = _uses_interaction_status(config)

    async with client.aio.live.connect(model=config.live_model, config=live_cfg) as session:
        await session.send_client_content(
            turns={
                "role": "user",
                "parts": [
                    {
                        "text": (
                            f"Re-speak this Persian sentence in ~{target_words} words "
                            f"(under {target_sec:.1f}s) with the exact same academic meaning:\n{text_fa}"
                        )
                    }
                ],
            },
            turn_complete=True,
        )
        pcm_out, _, out_text = await _receive_live_turn(session, use_status)

    if pcm_out:
        _write_pcm24k_wav(pcm_out, out_raw_wav)
        normalize_wav(out_raw_wav, out_norm_wav)
        return out_text or text_fa
    return text_fa


def condense_segment_with_live(
    text_fa: str,
    current_sec: float,
    target_sec: float,
    out_raw_wav: Path,
    out_norm_wav: Path,
    config: DubbingConfig,
) -> str:
    """Re-speak an overflowing Persian segment more concisely via Gemini Live."""
    return asyncio.run(
        _condense_segment_live_async(
            text_fa=text_fa,
            current_sec=current_sec,
            target_sec=target_sec,
            out_raw_wav=out_raw_wav,
            out_norm_wav=out_norm_wav,
            config=config,
        )
    )
