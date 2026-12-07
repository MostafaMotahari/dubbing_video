"""End-to-end resumable pipeline for dubbing long lecture videos into Persian."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from dubbing_video.config import ChunkScript, DubbingConfig, LectureGlossary
from dubbing_video.gemini_client import (
    cleanup_remote_file,
    condense_narration,
    create_genai_client,
    design_persian_voice,
    generate_chunk_script,
    synthesize_segment_tts,
    upload_and_wait,
)
from dubbing_video.gemini_live import condense_segment_with_live, dub_chunk_with_live
from dubbing_video.media import (
    AudioPlacement,
    build_timeline_wav,
    concatenate_wavs,
    detect_silences,
    extract_analysis_chunk,
    measure_wav_duration,
    mux_dubbed_video,
    normalize_wav,
    plan_chunks,
    probe_video,
    time_stretch_wav,
)
from dubbing_video.subtitles import GlobalSegment, write_lecture_notes, write_srt
from dubbing_video.timing import fit_segments_to_timeline

logger = logging.getLogger("dubbing_video")


@dataclass(frozen=True, slots=True)
class DubbingResult:
    """Artifacts produced by a completed dubbing run."""

    output_video: Path
    dubbed_audio: Path
    srt_path: Path | None
    notes_path: Path | None
    workdir: Path
    chunks_processed: int
    total_segments: int


def _choose_voice_for_speaker(speaker: str, config: DubbingConfig, primary_voice: str) -> str:
    lowered = speaker.strip().lower()
    if any(tok in lowered for tok in ("student", "question", "audience", "دانشجو")):
        return config.student_voice
    return primary_voice


def _resolve_primary_voice(client, workdir: Path, config: DubbingConfig) -> str:
    if config.mode == "live" or not config.design_voice_prompt:
        return config.voice

    voice_cache = workdir / "designed_voice.json"
    if voice_cache.exists():
        data = json.loads(voice_cache.read_text(encoding="utf-8"))
        if data.get("prompt") == config.design_voice_prompt and data.get("voice_id"):
            logger.info("Reusing cached designed voice: %s", data["voice_id"])
            return str(data["voice_id"])

    logger.info("Designing custom Persian lecturer voice...")
    voice_id = design_persian_voice(
        client,
        description=config.design_voice_prompt,
        tts_model=config.tts_model,
    )
    voice_cache.write_text(
        json.dumps({"prompt": config.design_voice_prompt, "voice_id": voice_id}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Created custom voice ID: %s", voice_id)
    return voice_id


def _load_or_plan_chunks(
    input_video: Path,
    workdir: Path,
    duration_sec: float,
    has_audio: bool,
    config: DubbingConfig,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    silences_path = workdir / "silences.json"
    plan_path = workdir / "chunk_plan.json"

    if silences_path.exists():
        silences = [tuple(pair) for pair in json.loads(silences_path.read_text(encoding="utf-8"))]
    else:
        silences = detect_silences(input_video) if has_audio else []
        silences_path.write_text(json.dumps(silences, indent=2), encoding="utf-8")

    if plan_path.exists():
        chunk_ranges = [tuple(pair) for pair in json.loads(plan_path.read_text(encoding="utf-8"))]
        logger.info("Loaded cached chunk plan (%d chunks).", len(chunk_ranges))
    else:
        chunk_ranges = plan_chunks(
            duration_sec=duration_sec,
            silences=silences,
            target_sec=config.chunk_duration_sec,
            tolerance_sec=config.chunk_tolerance_sec,
        )
        plan_path.write_text(json.dumps(chunk_ranges, indent=2), encoding="utf-8")
        logger.info("Planned %d smart chunks (silence-aligned).", len(chunk_ranges))

    return chunk_ranges, silences


def run_dubbing_pipeline(config: DubbingConfig) -> DubbingResult:
    """Execute the full long-video Persian dubbing pipeline with disk caching/resume."""
    input_video = config.input_video.resolve()
    if not input_video.exists():
        raise FileNotFoundError(f"Input video not found: {input_video}")

    output_video = config.resolved_output_video().resolve()
    workdir = config.resolved_workdir().resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    logger.info("Probing video metadata: %s", input_video.name)
    info = probe_video(input_video)
    logger.info(
        "Duration: %.1fs | Resolution: %dx%d | Audio: %s | Mode: %s",
        info.duration_sec,
        info.width,
        info.height,
        info.has_audio,
        config.mode,
    )

    chunk_ranges, silences = _load_or_plan_chunks(
        input_video=input_video,
        workdir=workdir,
        duration_sec=info.duration_sec,
        has_audio=info.has_audio,
        config=config,
    )

    client = create_genai_client(api_key=config.api_key) if config.mode == "tts" else None
    primary_voice = (
        _resolve_primary_voice(client, workdir, config)
        if client is not None
        else config.voice
    )

    glossary_path = workdir / "glossary.json"
    if glossary_path.exists():
        glossary = LectureGlossary.model_validate_json(glossary_path.read_text(encoding="utf-8"))
    else:
        glossary = LectureGlossary(course_domain=config.course_topic, terms=list(config.custom_terms))

    rolling_summary = ""
    chunk_wavs: list[Path] = []
    chunk_scripts: list[tuple[float, ChunkScript]] = []
    global_segments: list[GlobalSegment] = []

    for idx, (chunk_start, chunk_end) in enumerate(chunk_ranges):
        chunk_dir = workdir / f"chunk_{idx:04d}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        chunk_duration = chunk_end - chunk_start
        logger.info(
            "=== Chunk %d/%d [%.1fs -> %.1fs, %.1fs] ===",
            idx + 1,
            len(chunk_ranges),
            chunk_start,
            chunk_end,
            chunk_duration,
        )

        script_path = chunk_dir / "script.json"
        raw_wavs: list[Path] = []

        if config.mode == "live":
            if script_path.exists():
                script = ChunkScript.model_validate_json(script_path.read_text(encoding="utf-8"))
                cached_wavs = [chunk_dir / f"seg_{s_idx:04d}_norm.wav" for s_idx in range(len(script.segments))]
                if all(p.exists() for p in cached_wavs):
                    raw_wavs = cached_wavs
                    logger.info("Loaded cached Live script & audio (%d segments).", len(script.segments))

            if not raw_wavs and not (script_path.exists() and not ChunkScript.model_validate_json(script_path.read_text(encoding="utf-8")).segments):
                script, raw_wavs = dub_chunk_with_live(
                    input_video=input_video,
                    chunk_index=idx,
                    chunk_start=chunk_start,
                    chunk_end=chunk_end,
                    silences=silences,
                    chunk_dir=chunk_dir,
                    rolling_summary=rolling_summary,
                    config=config,
                )
                script_path.write_text(script.model_dump_json(indent=2), encoding="utf-8")
            elif script_path.exists() and not raw_wavs:
                script = ChunkScript.model_validate_json(script_path.read_text(encoding="utf-8"))
        else:
            assert client is not None
            if script_path.exists():
                script = ChunkScript.model_validate_json(script_path.read_text(encoding="utf-8"))
                logger.info("Loaded cached Persian script (%d segments).", len(script.segments))
            else:
                analysis_mp4 = chunk_dir / "analysis.mp4"
                if not analysis_mp4.exists():
                    logger.info("Extracting lightweight analysis clip...")
                    extract_analysis_chunk(
                        input_video=input_video,
                        start_sec=chunk_start,
                        end_sec=chunk_end,
                        out_path=analysis_mp4,
                        max_height=config.analysis_max_height,
                        has_audio=info.has_audio,
                    )

                logger.info("Uploading chunk to Gemini Files API...")
                uploaded = upload_and_wait(client, analysis_mp4)
                try:
                    logger.info("Adapting lecture chunk to natural academic Persian...")
                    script = generate_chunk_script(
                        client=client,
                        uploaded_video=uploaded,
                        chunk_index=idx,
                        total_chunks=len(chunk_ranges),
                        chunk_duration_sec=chunk_duration,
                        glossary=glossary,
                        rolling_summary=rolling_summary,
                        config=config,
                    )
                finally:
                    if not config.keep_remote_files:
                        cleanup_remote_file(client, uploaded.name)

                script_path.write_text(script.model_dump_json(indent=2), encoding="utf-8")

        if script.lecture_title_fa and not glossary.lecture_title_fa:
            glossary.lecture_title_fa = script.lecture_title_fa
        glossary.merge_terms(script.new_terms)
        glossary_path.write_text(glossary.model_dump_json(indent=2), encoding="utf-8")
        if script.chunk_summary:
            rolling_summary = script.chunk_summary

        chunk_scripts.append((chunk_start, script))

        chunk_wav = chunk_dir / "dubbed_chunk.wav"
        if not script.segments:
            if not chunk_wav.exists():
                build_timeline_wav([], total_duration_sec=chunk_duration, out_wav=chunk_wav)
            chunk_wavs.append(chunk_wav)
            continue

        # Synthesize TTS WAVs if running in TTS mode
        if config.mode == "tts":
            assert client is not None
            for s_idx, seg in enumerate(script.segments):
                raw_wav = chunk_dir / f"seg_{s_idx:04d}_raw.wav"
                norm_wav = chunk_dir / f"seg_{s_idx:04d}_norm.wav"
                seg_voice = _choose_voice_for_speaker(seg.speaker, config, primary_voice)

                if not norm_wav.exists():
                    logger.info(
                        "  TTS segment %d/%d [%.1fs-%.1fs]: %s",
                        s_idx + 1,
                        len(script.segments),
                        seg.start_sec,
                        seg.end_sec,
                        seg.persian_narration[:60],
                    )
                    synthesize_segment_tts(
                        client=client,
                        text=seg.persian_narration,
                        voice=seg_voice,
                        style=seg.delivery_style,
                        out_wav=raw_wav,
                        model=config.tts_model,
                    )
                    normalize_wav(raw_wav, norm_wav)
                raw_wavs.append(norm_wav)

        raw_durations = [measure_wav_duration(w) for w in raw_wavs]

        # Time-fit segments & optionally condense extreme overflows
        plans = fit_segments_to_timeline(
            segments=script.segments,
            raw_durations=raw_durations,
            chunk_duration_sec=chunk_duration,
            max_speedup=config.max_speedup,
        )

        if config.condense_overflow and any(p.needs_condense for p in plans):
            updated = False
            for p in plans:
                if not p.needs_condense:
                    continue
                target_dur = p.available_sec * min(1.12, config.max_speedup)
                logger.info(
                    "  Condensing segment %d (%.1fs audio -> %.1fs slot)...",
                    p.index + 1,
                    p.raw_duration_sec,
                    p.available_sec,
                )
                raw_wav = chunk_dir / f"seg_{p.index:04d}_raw.wav"
                norm_wav = raw_wavs[p.index]

                if config.mode == "live":
                    shorter_text = condense_segment_with_live(
                        text_fa=p.segment.persian_narration,
                        current_sec=p.raw_duration_sec,
                        target_sec=target_dur,
                        out_raw_wav=raw_wav,
                        out_norm_wav=norm_wav,
                        config=config,
                    )
                    if shorter_text != p.segment.persian_narration:
                        script.segments[p.index].persian_narration = shorter_text
                    raw_durations[p.index] = measure_wav_duration(norm_wav)
                    updated = True
                else:
                    assert client is not None
                    shorter_text = condense_narration(
                        client=client,
                        text_fa=p.segment.persian_narration,
                        current_sec=p.raw_duration_sec,
                        target_sec=target_dur,
                        config=config,
                    )
                    if shorter_text != p.segment.persian_narration:
                        script.segments[p.index].persian_narration = shorter_text
                        seg_voice = _choose_voice_for_speaker(p.segment.speaker, config, primary_voice)
                        synthesize_segment_tts(
                            client=client,
                            text=shorter_text,
                            voice=seg_voice,
                            style=p.segment.delivery_style,
                            out_wav=raw_wav,
                            model=config.tts_model,
                        )
                        normalize_wav(raw_wav, norm_wav)
                        raw_durations[p.index] = measure_wav_duration(norm_wav)
                        updated = True

            if updated:
                script_path.write_text(script.model_dump_json(indent=2), encoding="utf-8")
                plans = fit_segments_to_timeline(
                    segments=script.segments,
                    raw_durations=raw_durations,
                    chunk_duration_sec=chunk_duration,
                    max_speedup=config.max_speedup,
                )

        # Stretch clips gently if needed and build exact chunk audio timeline
        placements: list[AudioPlacement] = []
        for p in plans:
            fitted_wav = chunk_dir / f"seg_{p.index:04d}_fitted.wav"
            if not fitted_wav.exists():
                time_stretch_wav(
                    in_wav=raw_wavs[p.index],
                    out_wav=fitted_wav,
                    speed_factor=p.speed_factor,
                )
            placements.append(AudioPlacement(start_sec=p.start_sec, wav_path=fitted_wav))
            global_segments.append(
                GlobalSegment(
                    start_sec=chunk_start + p.start_sec,
                    end_sec=chunk_start + p.start_sec + p.fitted_duration_sec,
                    speaker=p.segment.speaker,
                    persian_narration=p.segment.persian_narration,
                    source_summary=p.segment.source_summary,
                )
            )

        build_timeline_wav(placements, total_duration_sec=chunk_duration, out_wav=chunk_wav)
        chunk_wavs.append(chunk_wav)

    full_dub_wav = workdir / "full_dubbed_fa.wav"
    logger.info("Concatenating %d dubbed audio chunks...", len(chunk_wavs))
    concatenate_wavs(chunk_wavs, full_dub_wav)

    srt_path: Path | None = None
    if config.export_srt:
        srt_path = output_video.with_suffix(".fa.srt")
        write_srt(global_segments, srt_path)
        logger.info("Saved Persian subtitles: %s", srt_path)

    notes_path: Path | None = None
    if config.export_notes:
        notes_path = output_video.with_suffix(".notes.md")
        write_lecture_notes(glossary, chunk_scripts, notes_path)
        logger.info("Saved bilingual lecture notes: %s", notes_path)

    logger.info("Muxing final Persian-dubbed video: %s", output_video)
    mux_dubbed_video(
        original_video=input_video,
        dubbed_wav=full_dub_wav,
        out_video=output_video,
        original_volume=config.original_volume,
        has_original_audio=info.has_audio,
        srt_path=srt_path,
    )
    logger.info("Done! Output video: %s", output_video)

    return DubbingResult(
        output_video=output_video,
        dubbed_audio=full_dub_wav,
        srt_path=srt_path,
        notes_path=notes_path,
        workdir=workdir,
        chunks_processed=len(chunk_ranges),
        total_segments=len(global_segments),
    )
