"""Persistent job queue shared by the web server and the dubbing worker."""

import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit


VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
YOUTUBE_HOSTS = {"youtu.be", "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}
MAX_URL_LENGTH = 8192
FILES = {"video": "lecture.fa.mp4", "subtitles": "lecture.fa.srt", "notes": "lecture.notes.md"}
ACTIVE = ("queued", "listing", "processing")
STOPPING = ("cancelling", "deleting")
STOPPED = ("cancelled", "deleted")
YOUTUBE_DOWNLOADERS = {"yt-dlp": "yt-dlp", "vidkraken": "VidKraken"}
DOWNLOADER_LABELS = {**YOUTUBE_DOWNLOADERS, "direct": "Direct download"}


class SourceError(Exception):
    """A download or playlist error suitable for the job page."""


def youtube_url(raw: str) -> str:
    """Accept known YouTube link forms and rebuild the URL using validated IDs."""
    invalid = ValueError("Enter a YouTube video or playlist link.")
    raw = raw.strip()
    if not raw or len(raw) > 2048:
        raise invalid
    try:
        url = urlsplit(raw if "://" in raw else "https://" + raw)
        query = parse_qs(url.query)
        host = url.netloc.lower()
    except ValueError:
        raise invalid from None
    if url.scheme not in {"https", "http"}:
        raise invalid
    path = url.path.rstrip("/")
    if host == "youtu.be":
        video_id = path.removeprefix("/")
    elif host in {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}:
        if path == "/playlist":
            playlist = query.get("list", [""])[0]
            if re.fullmatch(r"[A-Za-z0-9_-]{2,150}", playlist):
                return f"https://www.youtube.com/playlist?list={playlist}"
            raise invalid
        if path == "/watch":
            video_id = query.get("v", [""])[0]
        elif path.startswith(("/shorts/", "/live/", "/embed/")):
            video_id = path.split("/", 2)[2]
        else:
            raise invalid
    else:
        raise invalid
    if not VIDEO_ID.fullmatch(video_id):
        raise invalid
    return f"https://www.youtube.com/watch?v={video_id}"


def is_youtube_url(url: str) -> bool:
    return urlsplit(url).hostname in YOUTUBE_HOSTS


def source_url(raw: str) -> str:
    """Normalize YouTube links and preserve the query string of direct download URLs."""
    raw = raw.strip()
    invalid = ValueError("Enter a YouTube link or an HTTP(S) video download link.")
    if not raw or len(raw) > MAX_URL_LENGTH or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in raw):
        raise invalid
    try:
        url = urlsplit(raw if "://" in raw else "https://" + raw)
        if not url.hostname or url.username is not None or url.password is not None:
            raise invalid
        # Accessing port also validates malformed and out-of-range port numbers.
        url.port
    except ValueError:
        raise invalid from None
    if url.scheme not in {"http", "https"}:
        raise invalid
    if url.hostname in YOUTUBE_HOSTS:
        return youtube_url(raw)
    if "://" not in raw or not raw.lower().startswith(("http://", "https://")):
        raise invalid
    return raw.split("#", 1)[0]


def direct_title(url: str, filename: str | None = None) -> str:
    name = filename or unquote(urlsplit(url).path)
    return Path(name.replace("\\", "/")).stem.strip()[:240] or "Direct video"


def data_directory() -> Path:
    return Path(os.environ.get("DUBBING_DATA", "/data")).resolve()


@contextmanager
def database(root: Path):
    db = sqlite3.connect(root / "jobs.sqlite3", timeout=30)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


def initialize(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with database(root) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY, url TEXT NOT NULL, title TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'queued', error TEXT,
                downloader TEXT NOT NULL DEFAULT 'yt-dlp'
            );
            CREATE TABLE IF NOT EXISTS videos (
                job_id INTEGER NOT NULL, position INTEGER NOT NULL, youtube_id TEXT NOT NULL,
                title TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'queued', error TEXT,
                PRIMARY KEY (job_id, position)
            );
        """)
        db.execute("BEGIN IMMEDIATE")
        columns = {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}
        if "downloader" not in columns:
            db.execute("ALTER TABLE jobs ADD COLUMN downloader TEXT NOT NULL DEFAULT 'yt-dlp'")
            db.execute("""
                UPDATE jobs SET downloader = 'direct'
                WHERE url NOT LIKE 'https://www.youtube.com/watch?%'
                    AND url NOT LIKE 'https://www.youtube.com/playlist?%'
            """)


def video_directory(root: Path, job_id: int, position: int) -> Path:
    return root / "jobs" / str(job_id) / str(position)


def output_directory(root: Path, job_id: int, position: int) -> Path:
    outputs = os.environ.get("DUBBING_OUTPUTS")
    if outputs:
        return Path(outputs).resolve() / str(job_id) / str(position)
    return video_directory(root, job_id, position)
