"""Gemini API client wrappers for video understanding, Persian script adaptation, and TTS."""

from __future__ import annotations

import base64
import json
import logging
import os
import time
import wave
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from tenacity import before_sleep_log, retry, retry_if_exception, stop_after_attempt, wait_exponential

from dubbing_video.config import (
    ChunkScript,
    DubbingConfig,
    LectureGlossary,
)
from dubbing_video.media import TARGET_CHANNELS, TARGET_SAMPLE_RATE, TARGET_SAMPLE_WIDTH

logger = logging.getLogger("dubbing_video")


def sanitize_proxy_env() -> None:
    """Fix unsupported `socks://` proxy URLs (common on Linux desktops) for httpx2."""
    has_http_proxy = bool(os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"))
    for var in ("ALL_PROXY", "all_proxy"):
        val = os.environ.get(var, "")
        if val.startswith("socks://"):
            if has_http_proxy:
                os.environ.pop(var, None)
            else:
                os.environ[var] = "socks5://" + val.removeprefix("socks://")


def create_genai_client(api_key: str | None = None) -> genai.Client:
    """Create a Google GenAI client configured for `v1beta` (required for 3.8 TTS & voices)."""
    load_dotenv()
    sanitize_proxy_env()
    kwargs: dict[str, Any] = {"http_options": {"api_version": "v1beta"}}
    if api_key:
        kwargs["api_key"] = api_key
    return genai.Client(**kwargs)


def _is_retryable_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    if any(code in msg for code in ("400", "401", "403", "404", "invalid", "permission")):
        return False
    return True


@retry(
    retry=retry_if_exception(_is_retryable_error),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    reraise=True,
)
def upload_and_wait(client: genai.Client, video_path: Path, poll_sec: float = 3.0) -> Any:
    """Upload a video chunk via the Files API and wait until its state is ACTIVE."""
    uploaded = client.files.upload(file=str(video_path))
    while not uploaded.state or uploaded.state.name != "ACTIVE":
        if uploaded.state and uploaded.state.name == "FAILED":
            raise RuntimeError(f"Gemini Files API failed processing {video_path.name}")
        time.sleep(poll_sec)
        uploaded = client.files.get(name=uploaded.name)
    return uploaded


def cleanup_remote_file(client: genai.Client, file_name: str) -> None:
    """Best-effort deletion of an uploaded file from the Gemini Files API."""
    try:
        client.files.delete(name=file_name)
    except Exception:
        pass


def design_persian_voice(
    client: genai.Client,
    description: str,
    tts_model: str = "gemini-3.8-flash-tts",
    display_name: str = "Persian University Lecturer",
    gender: str = "male",
) -> str:
    """Create a persistent custom voice persona via Gemini Voice Design."""
    created = client.voices.create(
        store=True,
        voice={
            "model": tts_model,
            "type": "prompted",
            "display_name": display_name,
            "gender": gender,
            "language_code": "fa-IR",
            "prompted": {"input": description},
        },
    )
    return str(created.id)


def list_available_voices(client: genai.Client) -> list[dict[str, str]]:
    """Query the Gemini Extended Voice Library."""
    resp = client.voices.list(page_size=100)
    results: list[dict[str, str]] = []
    for v in getattr(resp, "voices", None) or []:
        results.append(
            {
                "id": str(getattr(v, "id", "")),
                "display_name": str(getattr(v, "display_name", "")),
                "language_code": str(getattr(v, "language_code", "")),
                "gender": str(getattr(v, "gender", "")),
                "description": str(getattr(v, "description", "")),
            }
        )
    return results


def _build_lecture_dubbing_prompt(
    chunk_index: int,
    total_chunks: int,
    chunk_duration_sec: float,
    glossary: LectureGlossary,
    rolling_summary: str,
    config: DubbingConfig,
) -> str:
    terms_json = json.dumps(
        [{"english": t.english, "persian": t.persian} for t in glossary.terms[-40:]],
        ensure_ascii=False,
    )
    topic_line = config.course_topic.strip() or glossary.course_domain or "University Lecture"
    term_policy = (
        "When an established English technical term is widely used by Iranian university "
        "professors (e.g., Gradient Descent, Eigenvalue, Backpropagation, Pipeline, Cache), "
        "keep the English term naturally inside the Persian sentence OR write its smooth Persian "
        "form alongside it on first mention—never use awkward, unreadable literal translations."
        if config.keep_english_terms
        else "Prefer clear, standard Iranian academic Persian terminology wherever natural."
    )

    return f"""You are an expert Iranian university professor and educational dubbing director.
You are watching chunk {chunk_index + 1} of {total_chunks} (duration: {chunk_duration_sec:.1f} seconds) of a university lecture on: {topic_line}.

Context from earlier parts of this lecture:
- Rolling summary so far: {rolling_summary or "(This is the opening segment of the lecture.)"}
- Established terminology glossary: {terms_json}

Your task:
Watch both the visuals (slides, equations, diagrams, code, whiteboard) and listen to the lecturer's speech, then produce a timed, fluent **Persian (Iranian academic Persian / فارسی علمی و روان)** dubbing script for this chunk.

Critical rules for quality & synchronization:
1. **NO word-for-word translation**: Do NOT translate literally sentence-by-sentence. Understand the professor's full pedagogical point (including what they point to on the slide/board like "this term here" -> name the actual variable/concept visible on screen!) and express it as a knowledgeable, articulate Iranian professor teaching naturally in Persian.
2. **Spoken Iranian academic style**: Use natural spoken-yet-scholarly Persian (لحن تدریس دانشگاهی روان و صمیمی، نه کتابیِ خشک و نه محاوره‌ایِ شلخته). Avoid stiff passive calques like «توسطِ ... انجام شده است». Use active, clear phrasing.
3. **Timing budget (VERY IMPORTANT)**:
   - Group micro-phrases into coherent pedagogical segments (~6 to 22 seconds each; skip pure silence).
   - Every `start_sec` and `end_sec` MUST be relative to THIS chunk (`0.0 <= start_sec < end_sec <= {chunk_duration_sec:.2f}`) and strictly non-overlapping.
   - Spoken Persian averages ~2.2 to 2.5 words per second. Size each `persian_narration` so it comfortably fits inside `(end_sec - start_sec)` seconds at a natural teaching pace! Leave brief breathing room where the lecturer pauses.
4. **TTS-ready text**:
   - `persian_narration` is passed verbatim to Gemini 3.8 TTS. Write ONLY the exact words to be spoken (with proper Persian punctuation `،` `.` `؟` and optional `<short pause>` if a deliberate teaching beat helps). NEVER put stage directions, speaker prefixes, or parenthetical notes inside `persian_narration`.
   - Write numbers and mathematical symbols as how a professor says them in Persian (e.g. «ایکس به توان دو» or «ماتریس آ» instead of raw ASCII symbols like `x^2` or `->` that might be mispronounced).
   - {term_policy}
5. **Delivery style**: Set `delivery_style` to a concise English cue (e.g. `"calm, clear, and engaging university lecturer"` or `"emphatic and insightful"`).
6. **Continuity**: Update `chunk_summary` and `new_terms` so subsequent chunks stay 100% consistent in terminology and narrative flow.
"""


@retry(
    retry=retry_if_exception(_is_retryable_error),
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=2, min=3, max=15),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def generate_chunk_script(
    client: genai.Client,
    uploaded_video: Any,
    chunk_index: int,
    total_chunks: int,
    chunk_duration_sec: float,
    glossary: LectureGlossary,
    rolling_summary: str,
    config: DubbingConfig,
) -> ChunkScript:
    """Analyze a video chunk with Gemini and produce a structured Persian dubbing script."""
    prompt = _build_lecture_dubbing_prompt(
        chunk_index=chunk_index,
        total_chunks=total_chunks,
        chunk_duration_sec=chunk_duration_sec,
        glossary=glossary,
        rolling_summary=rolling_summary,
        config=config,
    )

    interaction = client.interactions.create(
        model=config.understanding_model,
        input=[
            {
                "type": "video",
                "uri": uploaded_video.uri,
                "mime_type": uploaded_video.mime_type or "video/mp4",
                "resolution": config.video_resolution,
            },
            {"type": "text", "text": prompt},
        ],
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": ChunkScript.model_json_schema(),
        },
    )

    if not interaction.output_text:
        raise RuntimeError(f"Empty script output from {config.understanding_model} on chunk {chunk_index}")
    script = ChunkScript.model_validate_json(interaction.output_text)
    script.chunk_index = chunk_index
    return script


@retry(
    retry=retry_if_exception(_is_retryable_error),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1.5, min=2, max=20),
    reraise=True,
)
def condense_narration(
    client: genai.Client,
    text_fa: str,
    current_sec: float,
    target_sec: float,
    config: DubbingConfig,
) -> str:
    """Tighten a Persian segment so its spoken duration fits comfortably inside `target_sec`."""
    ratio = max(0.45, min(0.9, target_sec / max(0.5, current_sec)))
    target_words = max(4, int(len(text_fa.split()) * ratio * 0.92))
    prompt = (
        "Rewrite the following Persian university lecture narration so it conveys the exact same "
        f"core academic point more concisely—targeting roughly {target_words} words (about "
        f"{target_sec:.1f} seconds of natural speech). Keep it fluent, natural Iranian academic "
        "Persian, ready to be read aloud verbatim (no brackets, no notes, no quotes):\n\n"
        f"{text_fa}"
    )
    interaction = client.interactions.create(
        model=config.understanding_model,
        input=prompt,
    )
    condensed = (interaction.output_text or "").strip()
    return condensed or text_fa


def _ensure_wav_file(audio_bytes: bytes, out_wav: Path) -> Path:
    """Write TTS audio bytes to `out_wav`, wrapping raw L16 PCM only if no RIFF header exists."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if audio_bytes[:4] == b"RIFF":
        out_wav.write_bytes(audio_bytes)
        return out_wav

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(TARGET_CHANNELS)
        wf.setsampwidth(TARGET_SAMPLE_WIDTH)
        wf.setframerate(TARGET_SAMPLE_RATE)
        wf.writeframes(audio_bytes)
    return out_wav


@retry(
    retry=retry_if_exception(_is_retryable_error),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    reraise=True,
)
def synthesize_segment_tts(
    client: genai.Client,
    text: str,
    voice: str,
    style: str,
    out_wav: Path,
    model: str = "gemini-3.8-flash-tts",
) -> Path:
    """Synthesize a single Persian narration segment using Gemini 3.8 TTS."""
    annotation: dict[str, str] = {"type": "speech_metadata"}
    if style.strip():
        annotation["style"] = style.strip()

    interaction = client.interactions.create(
        model=model,
        input=[
            {
                "type": "user_input",
                "content": [
                    {
                        "type": "text",
                        "text": text,
                        "annotations": [annotation],
                    }
                ],
            }
        ],
        response_format={"type": "audio"},
        generation_config={
            "speech_config": [
                {"voice": voice},
            ]
        },
    )

    if not interaction.output_audio or not interaction.output_audio.data:
        raise RuntimeError(f"TTS model {model} returned no audio for text: {text[:60]!r}")

    audio_bytes = base64.b64decode(interaction.output_audio.data)
    return _ensure_wav_file(audio_bytes, out_wav)
