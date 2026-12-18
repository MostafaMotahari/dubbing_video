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
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from dubbing_video.config import DubbingConfig
from dubbing_video.jobs import (
    FILES, STOPPED, STOPPING, VIDEO_ID, SourceError, data_directory, database, direct_title, initialize, is_youtube_url,
    output_directory, source_url, video_directory,
)
from dubbing_video.media import probe_video
from dubbing_video.pipeline import run_dubbing_pipeline
from dubbing_video.vidkraken import ready_download

log = logging.getLogger(__name__)


class DirectDownloadHTTPError(SourceError):
    def __init__(self, status: int):
        self.status = status
        super().__init__(f"Video download failed with HTTP {status}.")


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
    if not is_youtube_url(url):
        title = direct_title(url)
        return title, [("", title)]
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


class HTTPVideoRedirect(HTTPRedirectHandler):
    """Allow download redirects to HTTP and HTTPS destinations."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            source_url(newurl)
        except ValueError:
            raise SourceError("The download redirected to an invalid HTTP(S) URL.") from None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_direct(url: str, directory: Path) -> str:
    """Stream a direct video file to disk and prepare an MP4 for the existing pipeline."""
    incoming = directory / "incoming"
    incoming.mkdir(exist_ok=True)
    downloaded = incoming / "source.download"
    opener = build_opener(HTTPVideoRedirect())
    request = Request(url, headers={"User-Agent": "DubbingStudio/1.0", "Accept-Encoding": "identity"})
    try:
        with opener.open(request, timeout=60) as response:
            if response.status != 200:
                raise SourceError(f"Download returned HTTP {response.status} instead of a complete file.")
            title = direct_title(response.url, response.headers.get_filename())
            with downloaded.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
            length = response.headers.get("Content-Length")
            if length is not None and downloaded.stat().st_size != int(length):
                raise SourceError("The video download was incomplete. Retry the job.")
    except HTTPError as exc:
        raise DirectDownloadHTTPError(exc.code) from None
    except (URLError, HTTPException, ConnectionError, TimeoutError, ValueError):
        raise SourceError("Could not download the video from this link. Check the link and retry.") from None

    # Restrict input to self-contained media containers, and keep the video stream
    # lossless where MP4 supports its codec. Playlist and external media references
    # are inappropriate for a direct file download.
    normalized = incoming / "source.mp4"
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-protocol_whitelist", "file,pipe",
        "-format_whitelist", "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpeg,mpegts,flv,asf,ogg,rm,ivf,wtv,mxf,nut",
        "-i", str(downloaded), "-map", "0:V:0", "-map", "0:a:0?",
    ]
    remux = subprocess.run([*command, "-c", "copy", str(normalized)], capture_output=True, text=True)
    if remux.returncode:
        transcode = subprocess.run([
            *command, "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:a", "aac", str(normalized),
        ], capture_output=True, text=True)
        if transcode.returncode:
            log.warning("Direct video could not be decoded: %s", transcode.stderr)
            raise SourceError("The link did not return a supported, playable video file.")
    try:
        probe_video(normalized)
    except (RuntimeError, ValueError):
        raise SourceError("The downloaded file is not a complete, playable video.") from None
    normalized.replace(directory / "source.mp4")
    downloaded.unlink()
    return title


def download_vidkraken(video_id: str, directory: Path) -> str:
    incoming = directory / "incoming"
    incoming.mkdir(exist_ok=True)
    checkpoint = incoming / "vidkraken.json"
    title, url = ready_download(video_id, checkpoint)
    try:
        download_direct(url, directory)
    except DirectDownloadHTTPError as exc:
        if exc.status in {403, 404, 410}:
            checkpoint.unlink(missing_ok=True)
        raise
    return title


def prepare_job(root: Path, job) -> None:
    job_id = job["id"]
    with database(root) as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT state FROM jobs WHERE id = ?", (job_id,)).fetchone()["state"] != "listing":
            return
        if db.execute("SELECT 1 FROM videos WHERE job_id = ? LIMIT 1", (job_id,)).fetchone():
            db.execute("UPDATE jobs SET state = 'processing' WHERE id = ?", (job_id,))
            finish_job(db, job_id)
            return
    title, entries = list_videos(job["url"])
    with database(root) as db:
        updated = db.execute("""
            UPDATE jobs SET title = ?, state = 'processing' WHERE id = ? AND state = 'listing'
        """, (title, job_id)).rowcount
        if not updated:
            return
        db.executemany(
            "INSERT INTO videos (job_id, position, youtube_id, title) VALUES (?, ?, ?, ?)",
            [(job_id, i, video_id, name) for i, (video_id, name) in enumerate(entries, 1)],
        )


def process_video(root: Path, job, video) -> None:
    key = (job["id"], video["position"])
    folder = video_directory(root, *key)
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "source.mp4"
    if not source.is_file():
        if is_youtube_url(job["url"]):
            if job["downloader"] == "vidkraken":
                title = download_vidkraken(video["youtube_id"], folder)
            else:
                title = download(video["youtube_id"], folder)
        else:
            title = download_direct(job["url"], folder)
        with database(root) as db:
            db.execute("UPDATE videos SET title = ? WHERE job_id = ? AND position = ?", (title, *key))
            if not is_youtube_url(job["url"]) or "/watch?" in job["url"]:
                db.execute("UPDATE jobs SET title = ? WHERE id = ?", (title, job["id"]))
    with database(root) as db:
        updated = db.execute("""
            UPDATE videos SET state = 'dubbing' WHERE job_id = ? AND position = ? AND state = 'downloading'
        """, key).rowcount
        if not updated:
            return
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
        db.execute("""
            UPDATE videos SET state = 'cancelled' WHERE state IN ('queued', 'downloading', 'dubbing')
                AND job_id IN (SELECT id FROM jobs WHERE state IN ('cancelling', 'cancelled', 'deleting', 'deleted'))
        """)
        db.execute("UPDATE videos SET state = 'queued' WHERE state IN ('downloading', 'dubbing')")
        for job in db.execute("SELECT id FROM jobs WHERE state = 'processing'").fetchall():
            finish_job(db, job["id"])


def migrate_outputs(root: Path) -> None:
    """Copy existing completed artifacts into the host output folder on upgrade."""
    with database(root) as db:
        completed = db.execute("""
            SELECT v.job_id, v.position FROM videos v JOIN jobs j ON j.id = v.job_id
            WHERE v.state = 'done' AND j.state != 'deleting'
        """).fetchall()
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


def job_stopped(root: Path, job_id: int) -> bool:
    with database(root) as db:
        return db.execute("SELECT state FROM jobs WHERE id = ?", (job_id,)).fetchone()["state"] in STOPPING + STOPPED


def pending_stops(root: Path) -> set[int]:
    with database(root) as db:
        return {row["id"] for row in db.execute("SELECT id FROM jobs WHERE state IN ('cancelling', 'deleting')")}


def delete_job_files(root: Path, job_id: int) -> None:
    """Remove both the worker's job directory and its exported output directory."""
    paths = {
        video_directory(root, job_id, 1).parent,
        output_directory(root, job_id, 1).parent,
    }
    for path in paths:
        if path.is_symlink():
            path.unlink()
        elif path.exists():
            shutil.rmtree(path)


def finalize_stopped_jobs(root: Path, stopped_jobs: set[int]) -> None:
    """Finish cancellation/deletion only after all affected workers have stopped."""
    for job_id in stopped_jobs:
        with database(root) as db:
            state = db.execute("SELECT state FROM jobs WHERE id = ?", (job_id,)).fetchone()["state"]
        if state == "cancelling":
            with database(root) as db:
                cancelled_videos = db.execute(
                    "SELECT position FROM videos WHERE job_id = ? AND state = 'cancelled'", (job_id,)
                ).fetchall()
            for video in cancelled_videos:
                cleanup_video(root, job_id, video["position"])
            with database(root) as db:
                db.execute("UPDATE jobs SET state = 'cancelled', error = NULL WHERE id = ? AND state = 'cancelling'",
                           (job_id,))
        elif state == "deleting":
            try:
                delete_job_files(root, job_id)
            except OSError as exc:
                log.warning("Could not delete files for job %s", job_id, exc_info=True)
                with database(root) as db:
                    db.execute("UPDATE jobs SET error = ? WHERE id = ? AND state = 'deleting'",
                               (f"Could not delete job files: {exc.strerror or type(exc).__name__}. Retrying.", job_id))
                continue
            with database(root) as db:
                db.execute("DELETE FROM videos WHERE job_id = ?", (job_id,))
                db.execute("""
                    UPDATE jobs SET state = 'deleted', url = '', title = '', error = NULL
                    WHERE id = ? AND state = 'deleting'
                """, (job_id,))


def process_task(root: Path, job, video) -> None:
    job_id = job["id"]
    if job_stopped(root, job_id):
        return
    if video is None:
        try:
            prepare_job(root, job)
        except Exception as exc:
            log.exception("Job %s failed", job_id)
            with database(root) as db:
                db.execute("""
                    UPDATE jobs SET state = 'failed', error = ? WHERE id = ? AND state = 'listing'
                """, (error_message(exc), job_id))
        return
    position = video["position"]
    error = None
    try:
        process_video(root, job, video)
    except Exception as exc:
        log.exception("Job %s video %s failed", job_id, position)
        error = error_message(exc)
    with database(root) as db:
        db.execute("""
            UPDATE videos SET state = ?, error = ? WHERE job_id = ? AND position = ?
                AND state IN ('downloading', 'dubbing')
        """, ("failed" if error else "done", error, job_id, position))
        finish_job(db, job_id)
    if error is None:
        cleanup_video(root, job_id, position)


def process_next(root: Path, active_task=None) -> bool:
    task = claim_task(root)
    if task is None:
        return False
    job, video = task
    if active_task is not None:
        active_task.value = job["id"]
    try:
        process_task(root, job, video)
    finally:
        if active_task is not None:
            active_task.value = 0
    return True


def run_worker(root: Path, active_task) -> None:
    # Each worker and its FFmpeg/yt-dlp subprocesses form a separate process group.
    os.setsid()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(processName)s %(levelname)s %(message)s")
    while True:
        if not process_next(root, active_task):
            time.sleep(1)


def supervise(root: Path, concurrency: int) -> None:
    ctx = multiprocessing.get_context("spawn")
    processes = []

    def start_worker(number):
        active_task = ctx.Value("q", 0)
        process = ctx.Process(target=run_worker, args=(root, active_task), name=f"video-worker-{number + 1}")
        process.start()
        return process, active_task

    try:
        for number in range(concurrency):
            processes.append(start_worker(number))
        while True:
            # A snapshot taken before inspecting workers prevents a newly
            # requested deletion from removing files before its worker stops.
            stops = pending_stops(root)
            all_checked = True
            for number, (process, active_task) in enumerate(processes):
                if process.exitcode is not None:
                    raise RuntimeError(f"{process.name} exited with code {process.exitcode}")
                if not stops:
                    continue
                lock = active_task.get_lock()
                if not lock.acquire(timeout=0.1):
                    all_checked = False
                    continue
                try:
                    job_id = active_task.value
                    cancelled = job_id in stops
                    if cancelled:
                        # Holding the reservation lock prevents the worker from
                        # switching to a different task between checking and killing.
                        os.killpg(process.pid, signal.SIGKILL)
                finally:
                    lock.release()
                if cancelled:
                    process.join()
                    log.info("Cancelled job %s in %s", job_id, process.name)
                    processes[number] = start_worker(number)
            if all_checked:
                finalize_stopped_jobs(root, stops)
            time.sleep(1)
    finally:
        for process, _ in processes:
            if process.is_alive():
                process.terminate()
        for process, _ in processes:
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
        finalize_stopped_jobs(root, pending_stops(root))
        migrate_outputs(root)
        log.info("Starting %s concurrent video workers", concurrency)
        supervise(root, concurrency)


if __name__ == "__main__":
    main()
