"""Persian university lecture video dubbing pipeline powered by Gemini."""

from dubbing_video.cli import main
from dubbing_video.config import ChunkScript, DubSegment, DubbingConfig, GlossaryTerm, LectureGlossary
from dubbing_video.pipeline import (
    BatchDubbingResult,
    DubbingResult,
    discover_videos,
    run_batch_pipeline,
    run_dubbing_pipeline,
)

__all__ = [
    "BatchDubbingResult",
    "ChunkScript",
    "DubSegment",
    "DubbingConfig",
    "DubbingResult",
    "GlossaryTerm",
    "LectureGlossary",
    "discover_videos",
    "main",
    "run_batch_pipeline",
    "run_dubbing_pipeline",
]
