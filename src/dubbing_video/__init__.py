"""Persian university lecture video dubbing pipeline powered by Gemini."""

from dubbing_video.cli import main
from dubbing_video.config import ChunkScript, DubSegment, DubbingConfig, GlossaryTerm, LectureGlossary
from dubbing_video.pipeline import DubbingResult, run_dubbing_pipeline

__all__ = [
    "ChunkScript",
    "DubSegment",
    "DubbingConfig",
    "DubbingResult",
    "GlossaryTerm",
    "LectureGlossary",
    "main",
    "run_dubbing_pipeline",
]
