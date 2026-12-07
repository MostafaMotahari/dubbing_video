"""Configuration and structured schemas for the Persian lecture dubbing pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class GlossaryTerm(BaseModel):
    """A domain-specific term and its preferred Persian academic rendering."""

    english: str = Field(description="Original English term or symbol as used in the lecture.")
    persian: str = Field(
        description=(
            "Natural Persian academic equivalent or pronunciation guide "
            "(e.g. 'گرادیان کاهشی (Gradient Descent)')."
        )
    )
    notes: str = Field(default="", description="Brief context on usage or pronunciation.")


class LectureGlossary(BaseModel):
    """Shared terminology and context across all chunks of a lecture."""

    lecture_title_fa: str = Field(default="", description="Natural Persian title of the lecture.")
    course_domain: str = Field(default="", description="Academic field or course topic.")
    terms: list[GlossaryTerm] = Field(default_factory=list)

    def merge_terms(self, new_terms: list[GlossaryTerm]) -> None:
        """Add new terms if their normalized English form is not yet tracked."""
        seen = {t.english.strip().lower() for t in self.terms}
        for term in new_terms:
            key = term.english.strip().lower()
            if key and key not in seen:
                seen.add(key)
                self.terms.append(term)


class DubSegment(BaseModel):
    """A single timed Persian dubbing segment within a video chunk."""

    start_sec: float = Field(
        ge=0.0,
        description="Segment start timestamp in seconds, relative to the start of this chunk.",
    )
    end_sec: float = Field(
        gt=0.0,
        description="Segment end timestamp in seconds, relative to the start of this chunk.",
    )
    speaker: str = Field(
        default="Professor",
        description="Speaker role label (e.g., 'Professor', 'Student').",
    )
    source_summary: str = Field(
        description="Concise summary/transcript of what was said and shown on screen in this span."
    )
    persian_narration: str = Field(
        description=(
            "Natural, engaging Iranian academic Persian narration explaining the concept "
            "clearly—NOT a literal word-for-word translation. Contains only spoken text "
            "(no stage directions or brackets except optional <short pause>)."
        )
    )
    delivery_style: str = Field(
        default="clear, warm, and engaging university lecturer",
        description="Short English delivery hint for Gemini TTS speech_metadata.style.",
    )


class ChunkScript(BaseModel):
    """Structured dubbing script returned by Gemini for one video chunk."""

    chunk_index: int = Field(ge=0)
    lecture_title_fa: str = Field(
        default="",
        description="Suggested Persian title if not yet established.",
    )
    chunk_summary: str = Field(
        description="Concise 2-3 sentence summary of this chunk to maintain continuity."
    )
    new_terms: list[GlossaryTerm] = Field(
        default_factory=list,
        description="Important technical terms introduced in this chunk.",
    )
    segments: list[DubSegment] = Field(
        default_factory=list,
        description="Chronologically ordered, non-overlapping Persian dubbing segments.",
    )


@dataclass(slots=True)
class DubbingConfig:
    """Runtime settings for end-to-end lecture dubbing."""

    input_video: Path
    output_video: Path | None = None
    workdir: Path | None = None
    mode: Literal["live", "tts"] = "live"
    live_model: str = "gemini-4-live"
    live_thinking_level: Literal["MINIMAL", "LOW", "MEDIUM", "HIGH"] = "MINIMAL"
    live_batch_segments: int = 4
    live_send_video_frames: bool = True
    understanding_model: str = "gemini-4-hydrogen"
    tts_model: str = "gemini-3.8-flash-tts"
    voice: str = "Charon"
    student_voice: str = "Leda"
    design_voice_prompt: str | None = None
    chunk_duration_sec: float = 300.0
    chunk_tolerance_sec: float = 60.0
    video_resolution: Literal["low", "medium", "high"] = "low"
    analysis_max_height: int = 720
    max_speedup: float = 1.28
    condense_overflow: bool = True
    original_volume: float = 0.0
    course_topic: str = ""
    keep_english_terms: bool = True
    export_srt: bool = True
    export_notes: bool = True
    keep_remote_files: bool = False
    api_key: str | None = None
    custom_terms: list[GlossaryTerm] = field(default_factory=list)

    def resolved_output_video(self) -> Path:
        """Return output MP4 path, defaulting to `<stem>.fa.mp4` beside input."""
        if self.output_video is not None:
            return self.output_video
        return self.input_video.with_name(f"{self.input_video.stem}.fa.mp4")

    def resolved_workdir(self) -> Path:
        """Return persistent working/cache directory for resumable execution."""
        if self.workdir is not None:
            return self.workdir
        out = self.resolved_output_video()
        return out.parent / f".dub_work_{self.input_video.stem}"
