"""Persistent SQLite queue with concurrent, isolated video workers."""

import fcntl
import json
import logging
import multiprocessing
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from dubbing_video.config import DubbingConfig
from dubbing_video.jobs import FILES, VIDEO_ID, data_directory, database, initialize, output_directory, video_directory
from dubbing_video.pipeline import run_dubbing_pipeline

log = logging.getLogger(__name__)


class SourceError(Exception):
    """A download or playlist error suitable for the job page."""


def yt_dlp(*args: str) -> dict:
    result = subprocess.run(
        [sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-colors", "--no-progress", *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode:
        lines = [s.removeprefix("ERROR: ") for s in result.stderr.splitlines() if s.startswith("ERROR:")]
        raise SourceError(lines[-1][:600] if lines else "yt-dlp could not read this YouTube link.")
    if not result.stdout.strip():
        raise SourceError("No finished video was available to download.")
    return json.loads(result.stdout)


def list_videos(url: str) -> tuple[str, list[tuple[str, str]]]:
    if "/watch?" in url:
        video_id = url.rsplit("=", 1)[1]
        return video_id, [(video_id, video_id)]
    info = yt_dlp("--flat-playlist", "--dump-single-json", "--", url)
    videos = []
    for entry in info.get("entries") or []:
        entry = entry or {}
        video_id = entry.get("id") or ""
        videos.append((video_id, entry.get("title") or video_id or "Unavailable video"))
    if not videos:
        raise SourceError("This playlist is empty or unavailable.")
    return info.get("title") or "YouTube playlist", videos


def download(video_id: str, directory: Path) -> str:
    if not VIDEO_ID.fullmatch(video_id):
        raise SourceError("YouTube did not provide a video ID for this entry.")
    incoming = directory / "incoming"
    incoming.mkdir(exist_ok=True)
    info = yt_dlp(
        "--no-playlist", "-t", "mp4", "--match-filters", "!is_live & !is_upcoming",
        "--print", "after_move:%(.{title})j", "--no-simulate",
        "-o", str(incoming / "source.%(ext)s"), "--", f"https://www.youtube.com/watch?v={video_id}",
    )
    (incoming / "source.mp4").replace(directory / "source.mp4")
    return info.get("title") or video_id


def prepare_job(root: Path, job) -> None:
    job_id = job["id"]
    with database(root) as db:
        if db.execute("SELECT 1 FROM videos WHERE job_id = ? LIMIT 1", (job_id,)).fetchone():
            db.execute("UPDATE jobs SET state = 'processing' WHERE id = ?", (job_id,))
            finish_job(db, job_id)
            return
    title, entries = list_videos(job["url"])
    with database(root) as db:
        db.executemany(
            "INSERT INTO videos (job_id, position, youtube_id, title) VALUES (?, ?, ?, ?)",
            [(job_id, i, video_id, name) for i, (video_id, name) in enumerate(entries, 1)],
        )
        db.execute("UPDATE jobs SET title = ?, state = 'processing' WHERE id = ?", (title, job_id))


def process_video(root: Path, job, video) -> None:
    key = (job["id"], video["position"])
    folder = video_directory(root, *key)
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "source.mp4"
    if not source.is_file():
        title = download(video["youtube_id"], folder)
        with database(root) as db:
            db.execute("UPDATE videos SET title = ? WHERE job_id = ? AND position = ?", (title, *key))
            if "/watch?" in job["url"]:
                db.execute("UPDATE jobs SET title = ? WHERE id = ?", (title, job["id"]))
    with database(root) as db:
        db.execute("UPDATE videos SET state = 'dubbing' WHERE job_id = ? AND position = ?", key)
    # A killed ffmpeg process can leave partial cache files. Restart only this video.
    work = folder / "work"
    if work.exists():
        shutil.rmtree(work)
    output = output_directory(root, *key)
    output.mkdir(parents=True, exist_ok=True)
    run_dubbing_pipeline(
        DubbingConfig(input_video=source, output_video=output / FILES["video"], workdir=work),
        show_progress=False,
    )


def cleanup_video(root: Path, job_id: int, position: int) -> None:
    folder = video_directory(root, job_id, position)
    try:
        (folder / "source.mp4").unlink(missing_ok=True)
        for path in (folder / "work", folder / "incoming"):
            if path.exists():
                shutil.rmtree(path)
    except OSError:
        log.warning("Could not remove temporary media for job %s video %s", job_id, position, exc_info=True)


def error_message(exc: Exception) -> str:
    if isinstance(exc, SourceError):
        return str(exc)
    return f"Processing failed ({type(exc).__name__}). See the worker logs for details."


def claim_task(root: Path) -> tuple[sqlite3.Row, sqlite3.Row | None] | None:
    """Atomically reserve the oldest available job listing or individual video."""
    with database(root) as db:
        db.execute("BEGIN IMMEDIATE")
        job = db.execute("""
            SELECT j.* FROM jobs j WHERE j.state = 'queued'
                OR (j.state = 'processing' AND EXISTS (
                    SELECT 1 FROM videos WHERE job_id = j.id AND state = 'queued'
                ))
            ORDER BY j.id LIMIT 1
        """).fetchone()
        if job is None:
            return None
        job_id = job["id"]
        if job["state"] == "queued":
            db.execute("UPDATE jobs SET state = 'listing' WHERE id = ?", (job_id,))
            return job, None
        video = db.execute("""
            SELECT * FROM videos WHERE job_id = ? AND state = 'queued'
            ORDER BY position LIMIT 1
        """, (job_id,)).fetchone()
        db.execute("UPDATE videos SET state = 'downloading' WHERE job_id = ? AND position = ?",
                   (job_id, video["position"]))
        return job, video


def finish_job(db: sqlite3.Connection, job_id: int) -> None:
    counts = db.execute("""
        SELECT COUNT(*) AS total, COUNT(CASE WHEN state = 'done' THEN 1 END) AS done,
            COUNT(CASE WHEN state NOT IN ('done', 'failed') THEN 1 END) AS pending
        FROM videos WHERE job_id = ?
    """, (job_id,)).fetchone()
    if not counts["total"] or counts["pending"]:
        return
    state = "done"
    if counts["done"] < counts["total"]:
        state = "partial" if counts["done"] else "failed"
    db.execute("UPDATE jobs SET state = ? WHERE id = ? AND state = 'processing'", (state, job_id))


def recover_tasks(root: Path) -> None:
    """Return reservations from the previous worker instance to the queue."""
    with database(root) as db:
        db.execute("UPDATE jobs SET state = 'queued' WHERE state = 'listing'")
        db.execute("UPDATE videos SET state = 'queued' WHERE state IN ('downloading', 'dubbing')")
        for job in db.execute("SELECT id FROM jobs WHERE state = 'processing'").fetchall():
            finish_job(db, job["id"])


def migrate_outputs(root: Path) -> None:
    """Copy existing completed artifacts into the host output folder on upgrade."""
    with database(root) as db:
        completed = db.execute("SELECT job_id, position FROM videos WHERE state = 'done'").fetchall()
    for video in completed:
        key = (video["job_id"], video["position"])
        source = video_directory(root, *key)
        output = output_directory(root, *key)
        if source == output:
            continue
        for name in FILES.values():
            old = source / name
            new = output / name
            if old.is_file() and not new.exists():
                output.mkdir(parents=True, exist_ok=True)
                temporary = new.with_name(new.name + ".part")
                shutil.copyfile(old, temporary)
                temporary.replace(new)


def process_next(root: Path) -> bool:
    task = claim_task(root)
    if task is None:
        return False
    job, video = task
    job_id = job["id"]
    if video is None:
        try:
            prepare_job(root, job)
        except Exception as exc:
            log.exception("Job %s failed", job_id)
            with database(root) as db:
                db.execute("UPDATE jobs SET state = 'failed', error = ? WHERE id = ?", (error_message(exc), job_id))
        return True
    position = video["position"]
    error = None
    try:
        process_video(root, job, video)
    except Exception as exc:
        log.exception("Job %s video %s failed", job_id, position)
        error = error_message(exc)
    with database(root) as db:
        db.execute("UPDATE videos SET state = ?, error = ? WHERE job_id = ? AND position = ?",
                   ("failed" if error else "done", error, job_id, position))
        finish_job(db, job_id)
    if error is None:
        cleanup_video(root, job_id, position)
    return True


def run_worker(root: Path) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(processName)s %(levelname)s %(message)s")
    while True:
        if not process_next(root):
            time.sleep(1)


def supervise(root: Path, concurrency: int) -> None:
    ctx = multiprocessing.get_context("spawn")
    processes = []
    try:
        for number in range(concurrency):
            process = ctx.Process(target=run_worker, args=(root,), name=f"video-worker-{number + 1}")
            process.start()
            processes.append(process)
        while True:
            for process in processes:
                if process.exitcode is not None:
                    raise RuntimeError(f"{process.name} exited with code {process.exitcode}")
            time.sleep(1)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join()


def stop_worker(signum, frame) -> None:
    raise SystemExit(0)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    concurrency = int(os.environ.get("WORKER_CONCURRENCY", "2"))
    if concurrency < 1:
        raise ValueError("WORKER_CONCURRENCY must be a positive integer.")
    root = data_directory()
    initialize(root)
    signal.signal(signal.SIGTERM, stop_worker)
    # Single supervisor owns the shared volume and recovers work from dead processes.
    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        recover_tasks(root)
        migrate_outputs(root)
        log.info("Starting %s concurrent video workers", concurrency)
        supervise(root, concurrency)


if __name__ == "__main__":
    main()
