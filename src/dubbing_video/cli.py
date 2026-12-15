"""Command-line interface for the Persian university lecture dubbing pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dubbing_video.config import DubbingConfig
from dubbing_video.gemini_client import create_genai_client, list_available_voices
from dubbing_video.media import detect_silences, plan_chunks, probe_video
from dubbing_video.pipeline import discover_videos, run_batch_pipeline, run_dubbing_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dubbing-video",
        description=(
            "Dub long university lecture videos into natural academic Persian "
            "using Gemini 4 Live (default) or Gemini 4 + Gemini 3.8 TTS."
        ),
    )
    parser.add_argument(
        "input_video",
        nargs="?",
        type=Path,
        metavar="INPUT",
        help="Path to a lecture video file or a directory of lecture videos.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output MP4 path (for a single video) or output directory (when INPUT is a directory).",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="Working cache directory for resumable chunk/TTS artifacts.",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="When INPUT is a directory, recursively discover videos in subdirectories.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="In directory mode, re-dub videos even if the output .fa.mp4 already exists.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="In directory mode, abort immediately if any video fails instead of continuing.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    parser.add_argument(
        "--mode",
        default="live",
        choices=["live", "tts"],
        help=(
            "Dubbing backend: 'live' uses Gemini 4 Live WebSockets (default, unlimited RPM/RPD), "
            "'tts' uses two-stage video understanding + Gemini 3.8 TTS."
        ),
    )
    parser.add_argument(
        "--live-model",
        default="gemini-4-live",
        help="Gemini Live model for '--mode live' (default: gemini-4-live).",
    )
    parser.add_argument(
        "--thinking-level",
        default="MINIMAL",
        choices=["MINIMAL", "LOW", "MEDIUM", "HIGH"],
        help="Reasoning depth for gemini-4-live in '--mode live' (default: MINIMAL).",
    )
    parser.add_argument(
        "--no-video-frames",
        action="store_true",
        help="In '--mode live', send only lecture audio without slide/board JPEG frames.",
    )
    parser.add_argument(
        "--topic",
        default="",
        help="Optional course/lecture topic hint (e.g. 'Linear Algebra' or 'Operating Systems').",
    )
    parser.add_argument(
        "--voice",
        default="Charon",
        help="Primary lecturer voice name or custom voice_* ID (default: Charon).",
    )
    parser.add_argument(
        "--student-voice",
        default="Leda",
        help="Secondary voice for student questions if detected (default: Leda).",
    )
    parser.add_argument(
        "--design-voice",
        default=None,
        help=(
            "Natural-language prompt to generate & cache a custom Persian lecturer voice "
            "(e.g. 'Warm, articulate Iranian male professor in his 40s, clear baritone')."
        ),
    )
    parser.add_argument(
        "--list-voices",
        action="store_true",
        help="List voices available from the Gemini Extended Voice Library and exit.",
    )
    parser.add_argument(
        "--understanding-model",
        default="gemini-4-hydrogen",
        help="Gemini model for video+audio lecture adaptation (default: gemini-4-hydrogen).",
    )
    parser.add_argument(
        "--tts-model",
        default="gemini-3.8-flash-tts",
        choices=["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"],
        help="Gemini TTS model (default: gemini-3.8-flash-tts).",
    )
    parser.add_argument(
        "--chunk-minutes",
        type=float,
        default=5.0,
        help="Target chunk duration in minutes for long videos (default: 5.0).",
    )
    parser.add_argument(
        "--video-resolution",
        default="low",
        choices=["low", "medium", "high"],
        help="Gemini video token resolution; use 'high' for dense equations/code (default: low).",
    )
    parser.add_argument(
        "--original-volume",
        type=float,
        default=0.0,
        help="Mix level for original lecture audio in [0.0, 1.0] (default: 0.0 = muted).",
    )
    parser.add_argument(
        "--max-speedup",
        type=float,
        default=1.28,
        help="Maximum gentle tempo speedup before condensing long segments (default: 1.28).",
    )
    parser.add_argument(
        "--no-condense",
        action="store_true",
        help="Disable automatic Persian condensation pass on overflowing segments.",
    )
    parser.add_argument(
        "--literal-terms",
        action="store_true",
        help="Prefer pure Persian equivalents instead of keeping standard English technical terms.",
    )
    parser.add_argument("--no-srt", action="store_true", help="Skip generating .fa.srt subtitles.")
    parser.add_argument("--no-notes", action="store_true", help="Skip generating .notes.md guide.")
    parser.add_argument(
        "--keep-remote-files",
        action="store_true",
        help="Do not delete uploaded video chunks from Gemini Files API after processing.",
    )
    parser.add_argument(
        "--dry-run-plan",
        action="store_true",
        help="Only probe the video and print the silence-aligned chunk plan without calling Gemini.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.list_voices:
        client = create_genai_client()
        voices = list_available_voices(client)
        for v in voices:
            print(
                f"{v['id']:28s} | {v['display_name']:20s} | "
                f"{v['language_code']:8s} | {v['gender']:7s} | {v['description']}"
            )
        return 0

    if args.input_video is None:
        parser.error("INPUT (video file or directory) is required unless --list-voices is passed.")

    if args.dry_run_plan:
        targets = (
            discover_videos(args.input_video, recursive=args.recursive)
            if args.input_video.is_dir()
            else [args.input_video]
        )
        if not targets:
            print(f"No video files found in {args.input_video}")
            return 1
        for target in targets:
            info = probe_video(target)
            silences = detect_silences(target) if info.has_audio else []
            chunks = plan_chunks(
                duration_sec=info.duration_sec,
                silences=silences,
                target_sec=args.chunk_minutes * 60.0,
            )
            print(
                f"Video: {target} | {info.width}x{info.height} | "
                f"{info.duration_sec:.1f}s | audio={info.has_audio}"
            )
            print(f"Detected {len(silences)} silence intervals -> Planned {len(chunks)} chunks:")
            for i, (s, e) in enumerate(chunks, start=1):
                print(f"  Chunk {i:02d}: {s:8.2f}s -> {e:8.2f}s ({e - s:.2f}s)")
        return 0

    config = DubbingConfig(
        input_video=args.input_video,
        output_video=args.output,
        workdir=args.workdir,
        mode=args.mode,
        live_model=args.live_model,
        live_thinking_level=args.thinking_level,
        live_send_video_frames=not args.no_video_frames,
        understanding_model=args.understanding_model,
        tts_model=args.tts_model,
        voice=args.voice,
        student_voice=args.student_voice,
        design_voice_prompt=args.design_voice,
        chunk_duration_sec=max(30.0, args.chunk_minutes * 60.0),
        video_resolution=args.video_resolution,
        max_speedup=max(1.0, args.max_speedup),
        condense_overflow=not args.no_condense,
        original_volume=max(0.0, min(1.0, args.original_volume)),
        course_topic=args.topic,
        keep_english_terms=not args.literal_terms,
        export_srt=not args.no_srt,
        export_notes=not args.no_notes,
        keep_remote_files=args.keep_remote_files,
    )

    show_progress = not args.no_progress

    if args.input_video.is_dir():
        batch = run_batch_pipeline(
            input_dir=args.input_video,
            base_config=config,
            output_dir=args.output,
            recursive=args.recursive,
            overwrite=args.overwrite,
            continue_on_error=not args.stop_on_error,
            show_progress=show_progress,
        )
        print(
            f"\nBatch complete ({batch.total_discovered} videos): "
            f"succeeded={len(batch.succeeded)}, skipped={len(batch.skipped)}, failed={len(batch.failed)}"
        )
        for res in batch.succeeded:
            print(f"  [OK]   {res.output_video}")
        for path in batch.skipped:
            print(f"  [SKIP] {path}")
        for path, err in batch.failed:
            print(f"  [FAIL] {path}: {err}")
        return 1 if batch.failed else 0

    result = run_dubbing_pipeline(config, show_progress=show_progress)
    print(f"\nDubbed video : {result.output_video}")
    if result.srt_path:
        print(f"Subtitles    : {result.srt_path}")
    if result.notes_path:
        print(f"Lecture notes: {result.notes_path}")
    print(f"Work cache   : {result.workdir} ({result.chunks_processed} chunks, {result.total_segments} segments)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
