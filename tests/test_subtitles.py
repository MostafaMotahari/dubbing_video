"""Tests for SRT subtitles and Markdown lecture notes generation."""

from pathlib import Path

from dubbing_video.config import ChunkScript, DubSegment, GlossaryTerm, LectureGlossary
from dubbing_video.subtitles import GlobalSegment, write_lecture_notes, write_srt


def test_write_srt_formats_persian_and_strips_tags(tmp_path: Path):
    srt = write_srt(
        [
            GlobalSegment(
                start_sec=1.25,
                end_sec=6.5,
                speaker="Professor",
                persian_narration="امروز <short pause> درباره مشتق صحبت می‌کنیم.",
                source_summary="Today we talk about derivatives.",
            )
        ],
        tmp_path / "out.fa.srt",
    )
    text = srt.read_text(encoding="utf-8")
    assert "00:00:01,250 --> 00:00:06,500" in text
    assert "<short pause>" not in text
    assert "امروز درباره مشتق صحبت می‌کنیم." in text


def test_write_lecture_notes_includes_glossary_and_sections(tmp_path: Path):
    glossary = LectureGlossary(
        lecture_title_fa="مبانی جبر خطی",
        course_domain="Linear Algebra",
        terms=[GlossaryTerm(english="Eigenvalue", persian="مقدار ویژه (Eigenvalue)", notes="مهم")],
    )
    script = ChunkScript(
        chunk_index=0,
        chunk_summary="تعریف بردار ویژه و کاربرد آن.",
        segments=[
            DubSegment(
                start_sec=5.0,
                end_sec=12.0,
                speaker="Professor",
                source_summary="Defines eigenvectors.",
                persian_narration="بردار ویژه برداری است که جهتش تغییر نمی‌کند.",
            )
        ],
    )
    md = write_lecture_notes(glossary, [(0.0, script)], tmp_path / "notes.md")
    content = md.read_text(encoding="utf-8")
    assert "# مبانی جبر خطی" in content
    assert "`Eigenvalue`" in content
    assert "مقدار ویژه (Eigenvalue)" in content
    assert "[00:05]" in content
