"""Subtitle (.srt) and bilingual lecture study-notes (.md) generators."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dubbing_video.config import ChunkScript, DubSegment, LectureGlossary


@dataclass(frozen=True, slots=True)
class GlobalSegment:
    """A dubbing segment mapped onto the full lecture's global timeline."""

    start_sec: float
    end_sec: float
    speaker: str
    persian_narration: str
    source_summary: str


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _format_mmss(seconds: float) -> str:
    sec_total = max(0, int(round(seconds)))
    hours, rem = divmod(sec_total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _strip_tts_tags(text: str) -> str:
    return (
        text.replace("<short pause>", "")
        .replace("<long pause>", "")
        .replace("  ", " ")
        .strip()
    )


def write_srt(segments: list[GlobalSegment], out_srt: Path) -> Path:
    """Write a clean Persian SRT subtitle file."""
    out_srt.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        start = _format_srt_timestamp(seg.start_sec)
        end = _format_srt_timestamp(max(seg.start_sec + 0.5, seg.end_sec))
        text = _strip_tts_tags(seg.persian_narration)
        if not text:
            continue
        lines.append(f"{idx}\n{start} --> {end}\n{text}\n")

    out_srt.write_text("\n".join(lines), encoding="utf-8")
    return out_srt


def write_lecture_notes(
    glossary: LectureGlossary,
    chunk_scripts: list[tuple[float, ChunkScript]],
    out_md: Path,
) -> Path:
    """Write a structured Markdown study guide with glossary, summaries, and script."""
    out_md.parent.mkdir(parents=True, exist_ok=True)
    title = glossary.lecture_title_fa.strip() or "جزوه و متن دوبله فارسی درس"
    parts: list[str] = [f"# {title}\n"]
    if glossary.course_domain:
        parts.append(f"**حوزه / درس:** {glossary.course_domain}\n")

    if glossary.terms:
        parts.append("## واژه‌نامه تخصصی (Technical Glossary)\n")
        parts.append("| اصطلاح انگلیسی | معادل / توضیح فارسی | یادداشت |")
        parts.append("|---|---|---|")
        for term in glossary.terms:
            notes = term.notes.replace("|", "\\|")
            parts.append(
                f"| `{term.english}` | {term.persian.replace('|', '\\|')} | {notes} |"
            )
        parts.append("")

    parts.append("## خلاصه بخش‌ها و متن کامل دوبله\n")
    for chunk_offset, script in chunk_scripts:
        section_start = _format_mmss(chunk_offset)
        parts.append(f"### بخش {script.chunk_index + 1} (از {section_start})\n")
        if script.chunk_summary:
            parts.append(f"> {script.chunk_summary}\n")
        for seg in script.segments:
            ts = _format_mmss(chunk_offset + seg.start_sec)
            fa_clean = _strip_tts_tags(seg.persian_narration)
            parts.append(f"- **[{ts}] ({seg.speaker})**: {fa_clean}")
            if seg.source_summary:
                parts.append(f"  - *مفهوم اصلی*: {seg.source_summary}")
        parts.append("")

    out_md.write_text("\n".join(parts), encoding="utf-8")
    return out_md
