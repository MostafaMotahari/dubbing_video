"""Exercise the web queue, downloader handoff, recovery, and published artifacts."""

import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Barrier, Event, Thread

import pytest

pytest.importorskip("flask", reason="install the web extra to exercise the web interface")
from dubbing_video import vidkraken, worker
from dubbing_video.config import ChunkScript, DubSegment
from dubbing_video.jobs import FILES, database, source_url, video_directory, youtube_url
from dubbing_video.web import create_app


def drain_queue(root):
    while worker.process_next(root):
        pass


def client_and_token(root):
    client = create_app(root).test_client()
    page = client.get("/")
    token = re.search(rb'name="token" value="([a-f0-9]+)"', page.data).group(1).decode()
    return client, token


@pytest.mark.parametrize("url", [
    "https://youtu.be/abc12345_-A?t=2",
    "www.youtube.com/watch?v=abc12345_-A&list=PLabc",
    "https://m.youtube.com/shorts/abc12345_-A",
])
def test_video_link(url):
    assert youtube_url(url) == "https://www.youtube.com/watch?v=abc12345_-A"


def test_submit_validation(tmp_path):
    client, token = client_and_token(tmp_path)
    assert client.post("/jobs", data={"url": "https://youtube.com/playlist?list=PLabc"}).status_code == 403
    for url in ["example.org", "ftp://example.org/video.mp4", "https://youtube.com@localhost/watch?v=abc12345_-A",
                "https://youtube.com/redirect?q=https://example.org", "file:///tmp/a", "youtube.com/playlist"]:
        assert client.post("/jobs", data={"token": token, "url": url}).status_code == 400
    assert not worker.process_next(tmp_path)


def test_direct_source_url_preserves_signed_query():
    link = "https://files.example.org:8443/lecture%20one.mp4?token=A%2FB%2B%3D&key=abc"
    assert source_url(link) == link
    assert source_url(link + "#fragment") == link
    assert source_url("https://youtu.be/abc12345_-A") == "https://www.youtube.com/watch?v=abc12345_-A"


@pytest.fixture
def video_http_server(tmp_path, monkeypatch):
    poll_count = 0

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, result):
            data = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if (self.path != "/api/v2/download" or self.headers.get("Authorization") != "Bearer fixture-key"
                    or not self.headers.get("Idempotency-Key")
                    or body != {"url": "https://www.youtube.com/watch?v=abc12345_-A", "format": "1080"}):
                self.send_error(400)
                return
            self.send_json({"jobId": "fixture-job", "title": "Lecture One", "status": "IN_QUEUE"})

        def do_GET(self):
            nonlocal poll_count
            if self.path == "/api/v2/download/fixture-job":
                if self.headers.get("Authorization") != "Bearer fixture-key":
                    self.send_error(401)
                    return
                poll_count += 1
                if poll_count == 1:
                    self.send_json({"status": "IN_PROGRESS"})
                else:
                    self.send_json({
                        "status": "COMPLETED", "title": "Lecture One",
                        "downloadUrl": f"http://127.0.0.1:{self.server.server_port}/media",
                    })
                return
            if self.path == "/download?signature=A%2FB":
                self.send_response(302)
                self.send_header("Location", "/media")
                self.end_headers()
                return
            if self.path == "/media":
                if self.headers.get("Authorization"):
                    self.send_error(403)
                    return
                data = (tmp_path / "fixture.mp4").read_bytes()
                content_type = "application/octet-stream"
            else:
                data = b"<html>Download page</html>"
                content_type = "text/html"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Disposition", 'attachment; filename="Lecture One.mp4"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    monkeypatch.setenv("no_proxy", "127.0.0.1")
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("source", ["youtube", "vidkraken", "direct", "direct-avi"])
def test_web_to_dubbed_files(tmp_path, monkeypatch, request, source):
    outputs = tmp_path / "host-outputs"
    monkeypatch.setenv("DUBBING_OUTPUTS", str(outputs))
    # Feed yt-dlp a local metadata fixture and a real MP4, avoiding calls to YouTube.
    src = tmp_path / "fixture.mp4"
    codecs = ["-c:v", "libx264", "-c:a", "aac"]
    if source == "direct-avi":
        codecs = ["-c:v", "rawvideo", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-f", "avi"]
    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=s=160x90:d=2",
        "-f", "lavfi", "-i", "sine=duration=2", *codecs, str(src),
    ], check=True)
    info = tmp_path / "fixture.info.json"
    info.write_text(json.dumps({
        "id": "abc12345_-A", "title": "Lecture One", "ext": "mp4", "url": src.as_uri(),
        "extractor": "generic", "extractor_key": "Generic", "webpage_url": src.as_uri(),
    }))
    run_yt_dlp = worker.yt_dlp

    def fixture_download(*args):
        assert args[-2:] == ("--", "https://www.youtube.com/watch?v=abc12345_-A")
        return run_yt_dlp("--enable-file-urls", "--load-info-json", str(info), *args[:-2])

    def fake_live_chunk(*, chunk_dir, chunk_index, **kwargs):
        audio = chunk_dir / "sample.wav"
        with wave.open(str(audio), "wb") as wav:
            wav.setparams((1, 2, 24000, 0, "NONE", ""))
            wav.writeframes(bytes(24000))
        segment = DubSegment(start_sec=0, end_sec=1, source_summary="A lecture", persian_narration="درس")
        return ChunkScript(chunk_index=chunk_index, chunk_summary="Intro", segments=[segment]), [audio]

    monkeypatch.setattr(worker, "yt_dlp", fixture_download)
    monkeypatch.setattr("dubbing_video.pipeline.dub_chunk_with_live", fake_live_chunk)
    client, token = client_and_token(tmp_path)
    url = "https://youtu.be/abc12345_-A"
    duplicate_url = "www.youtube.com/watch?v=abc12345_-A"
    downloader = "yt-dlp"
    if source == "vidkraken":
        downloader = "vidkraken"
        monkeypatch.setenv("VIDKRAKEN_API_KEY", "fixture-key")
        monkeypatch.setattr(vidkraken, "API_URL", request.getfixturevalue("video_http_server") + "/api/v2")
        monkeypatch.setattr(vidkraken, "POLL_INTERVAL", 0)
        monkeypatch.setattr(worker, "yt_dlp", lambda *args: pytest.fail("VidKraken must download the selected video"))
    elif source != "youtube":
        url = request.getfixturevalue("video_http_server") + "/download?signature=A%2FB"
        duplicate_url = url
    response = client.post("/jobs", data={"url": url, "token": token, "downloader": downloader})
    assert response.status_code == 303
    duplicate = client.post("/jobs", data={"url": duplicate_url, "token": token, "downloader": downloader})
    assert duplicate.location == response.location
    assert client.get("/jobs/1/videos/1/video").status_code == 404
    drain_queue(tmp_path)
    assert not worker.process_next(tmp_path)
    page = client.get(response.location)
    assert b"Lecture One" in page.data and b"1 of 1 ready" in page.data
    for kind, suffix in [("video", ".fa.mp4"), ("subtitles", ".fa.srt"), ("notes", ".notes.md")]:
        artifact = client.get(f"/jobs/1/videos/1/{kind}")
        assert artifact.status_code == 200 and artifact.data
        assert "Lecture_One" + suffix in artifact.headers["Content-Disposition"]
        assert (outputs / "1" / "1" / FILES[kind]).read_bytes() == artifact.data
    assert not (outputs / "1" / "1" / "source.mp4").exists()
    assert client.get("/jobs/1/videos/1/source.mp4").status_code == 404
    if source == "vidkraken":
        assert b"VidKraken" in page.data


def test_vidkraken_resumes_pending_api_job(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDKRAKEN_API_KEY", "test")
    checkpoint = tmp_path / "vidkraken.json"
    calls = []

    def fake_api(key, path, payload=None, idempotency_key=None):
        calls.append((path, idempotency_key))
        if path == "/download":
            return {"jobId": "remote-id", "title": "Lecture"}
        if len(calls) == 2:
            raise worker.SourceError("Temporary API failure")
        return {"status": "COMPLETED", "downloadUrl": "https://cdn.example.com/media?signature=abc"}

    monkeypatch.setattr(vidkraken, "api_request", fake_api)
    with pytest.raises(worker.SourceError, match="Temporary API failure"):
        vidkraken.ready_download("abc12345_-A", checkpoint)
    assert json.loads(checkpoint.read_text())["job_id"] == "remote-id"
    assert vidkraken.ready_download("abc12345_-A", checkpoint) == (
        "Lecture", "https://cdn.example.com/media?signature=abc"
    )
    assert [path for path, _ in calls] == ["/download", "/download/remote-id", "/download/remote-id"]
    assert calls[0][1]


def test_downloader_selection_and_existing_queue_migration(tmp_path):
    with sqlite3.connect(tmp_path / "jobs.sqlite3") as db:
        db.executescript("""
            CREATE TABLE jobs (id INTEGER PRIMARY KEY, url TEXT NOT NULL, title TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'queued', error TEXT);
            INSERT INTO jobs (id,url,title) VALUES (1,'https://www.youtube.com/watch?v=abc12345_-A','Old video');
            INSERT INTO jobs (id,url,title) VALUES (2,'https://cdn.example.com/lecture.mp4','Old direct video');
        """)
    client, token = client_and_token(tmp_path)
    assert b"VidKraken" in client.get("/").data
    link = "https://youtu.be/abc12345_-A"
    assert client.post("/jobs", data={"url": link, "token": token, "downloader": "invalid"}).status_code == 400
    assert client.post("/jobs", data={"url": link, "token": token, "downloader": "yt-dlp"}).location == "/jobs/1"
    assert client.post("/jobs", data={"url": link, "token": token, "downloader": "vidkraken"}).location == "/jobs/3"
    assert client.post("/jobs", data={
        "url": "https://cdn.example.com/lecture.mp4", "token": token, "downloader": "vidkraken",
    }).location == "/jobs/2"
    with database(tmp_path) as db:
        assert [row["downloader"] for row in db.execute("SELECT downloader FROM jobs ORDER BY id")] == [
            "yt-dlp", "direct", "vidkraken"
        ]


def test_direct_download_rejects_non_video(tmp_path, video_http_server):
    client, token = client_and_token(tmp_path)
    client.post("/jobs", data={"url": video_http_server + "/html", "token": token})
    drain_queue(tmp_path)
    page = client.get("/jobs/1").data
    assert b"supported, playable video file" in page
    assert b"0 of 1 ready" in page
    assert client.get("/jobs/1/videos/1/video").status_code == 404


def test_existing_outputs_are_copied_to_host(tmp_path, monkeypatch):
    client, token = client_and_token(tmp_path)
    client.post("/jobs", data={"url": "https://youtu.be/abc12345_-A", "token": token})
    assert worker.process_next(tmp_path)
    old = video_directory(tmp_path, 1, 1)
    old.mkdir(parents=True)
    for name in FILES.values():
        (old / name).write_bytes(b"completed")
    with database(tmp_path) as db:
        db.execute("UPDATE videos SET state = 'done'")
        db.execute("UPDATE jobs SET state = 'done'")
    outputs = tmp_path / "host-outputs"
    monkeypatch.setenv("DUBBING_OUTPUTS", str(outputs))
    assert client.get("/jobs/1/videos/1/video").data == b"completed"
    worker.migrate_outputs(tmp_path)
    worker.migrate_outputs(tmp_path)
    for name in FILES.values():
        assert (outputs / "1" / "1" / name).read_bytes() == b"completed"
        assert (old / name).read_bytes() == b"completed"
    new_client, new_token = client_and_token(tmp_path / "fresh-queue")
    response = new_client.post("/jobs", data={"url": "https://youtu.be/abc12345_-A", "token": new_token})
    assert response.location == "/jobs/2"


@pytest.mark.parametrize("downloader", ["yt-dlp", "vidkraken"])
def test_playlist_partial_failure_and_restart(tmp_path, monkeypatch, downloader):
    client, token = client_and_token(tmp_path)
    playlist = "https://www.youtube.com/playlist?list=PLabc"
    client.post("/jobs", data={"url": playlist + "&si=ignored", "token": token, "downloader": downloader})
    ids = ["aaaaaaaaaaa", "bbbbbbbbbbb", "ccccccccccc"]

    def flat_playlist(*args):
        assert args == ("--flat-playlist", "--dump-single-json", "--", playlist)
        return {"title": "<Course>", "entries": [{"id": item, "title": item} for item in ids]}

    monkeypatch.setattr(worker, "yt_dlp", flat_playlist)
    seen = []

    def process(root, job, video):
        assert job["downloader"] == downloader
        seen.append(video["youtube_id"])
        if video["position"] == 2 and len(seen) == 2:
            raise worker.SourceError("Private video")
    monkeypatch.setattr(worker, "process_video", process)
    drain_queue(tmp_path)
    page = client.get("/jobs/1").data
    assert b"&lt;Course&gt;" in page and b"Private video" in page and b"2 of 3 ready" in page
    assert seen == ids
    assert client.post("/jobs/1/retry", data={"token": token}).status_code == 303
    # Simulate a worker killed mid-item after the retry was queued.
    with database(tmp_path) as db:
        db.execute("UPDATE jobs SET state = 'processing' WHERE id = 1")
        db.execute("UPDATE videos SET state = 'dubbing' WHERE position = 2")
    worker.recover_tasks(tmp_path)
    drain_queue(tmp_path)
    assert seen == [*ids, ids[1]]
    assert b"3 of 3 ready" in client.get("/jobs/1").data


def test_concurrent_workers_claim_distinct_videos(tmp_path, monkeypatch):
    client, token = client_and_token(tmp_path)
    client.post("/jobs", data={"url": "https://youtube.com/playlist?list=PLabc", "token": token})
    monkeypatch.setattr(worker, "list_videos", lambda url: ("Course", [("aaaaaaaaaaa", "One"), ("bbbbbbbbbbb", "Two")]))
    assert worker.process_next(tmp_path)
    barrier = Barrier(2, timeout=5)
    processed = []

    def process(root, job, video):
        processed.append(video["position"])
        barrier.wait()
        with database(root) as db:
            job_state = db.execute("SELECT state FROM jobs WHERE id = 1").fetchone()["state"]
        assert job_state == "processing"
        barrier.wait()

    monkeypatch.setattr(worker, "process_video", process)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(worker.process_next, [tmp_path, tmp_path])) == [True, True]
    assert sorted(processed) == [1, 2]
    assert b"2 of 2 ready" in client.get("/jobs/1").data
    assert not worker.process_next(tmp_path)


def test_delete_job_removes_all_files_and_queue_row(tmp_path, monkeypatch):
    outputs = tmp_path / "outputs"
    monkeypatch.setenv("DUBBING_OUTPUTS", str(outputs))
    client, token = client_and_token(tmp_path)
    link = "https://youtu.be/abc12345_-A"
    client.post("/jobs", data={"url": link, "token": token})
    assert b'Delete job #1' in client.get("/").data
    assert client.get("/jobs/1/delete").status_code == 405
    assert client.post("/jobs/1/delete").status_code == 403

    assert worker.process_next(tmp_path)
    folder = video_directory(tmp_path, 1, 1)
    folder.mkdir(parents=True)
    (folder / FILES["video"]).write_bytes(b"completed video")
    (folder / "source.mp4").write_bytes(b"cached source")
    output = outputs / "1" / "1"
    output.mkdir(parents=True)
    for name in FILES.values():
        (output / name).write_bytes(b"exported output")
    unrelated = outputs / "99" / "1"
    unrelated.mkdir(parents=True)
    (unrelated / FILES["video"]).write_bytes(b"keep")
    with database(tmp_path) as db:
        db.execute("UPDATE videos SET state = 'done'")
        db.execute("UPDATE jobs SET state = 'done'")
    assert client.post("/jobs/1/delete", data={"token": token}).location == "/"
    assert b"Deleting" in client.get("/").data
    assert client.get("/jobs/1/videos/1/video").status_code == 404
    # The pending deletion survives a worker restart.
    worker.recover_tasks(tmp_path)
    worker.finalize_stopped_jobs(tmp_path, worker.pending_stops(tmp_path))
    assert b'Delete job #1' not in client.get("/").data
    assert client.get("/jobs/1").status_code == 404
    assert client.get("/jobs/1/videos/1/video").status_code == 404
    assert not folder.parent.exists() and not output.parent.exists()
    assert (unrelated / FILES["video"]).read_bytes() == b"keep"
    with database(tmp_path) as db:
        assert db.execute("SELECT COUNT(*) FROM videos WHERE job_id=1").fetchone()[0] == 0
        assert db.execute("SELECT url FROM jobs WHERE id=1").fetchone()[0] == ""
    assert not worker.process_next(tmp_path)
    assert client.post("/jobs", data={"url": link, "token": token}).location == "/jobs/2"
    client.post("/jobs/2/delete", data={"token": token})
    assert not worker.process_next(tmp_path)
    worker.finalize_stopped_jobs(tmp_path, worker.pending_stops(tmp_path))
    assert client.get("/jobs/2").status_code == 404


def test_delete_during_playlist_listing_does_not_restore_job(tmp_path, monkeypatch):
    client, token = client_and_token(tmp_path)
    client.post("/jobs", data={"url": "https://youtube.com/playlist?list=PLabc", "token": token})

    def list_and_delete(url):
        client.post("/jobs/1/delete", data={"token": token})
        return "Course", [("aaaaaaaaaaa", "One")]

    monkeypatch.setattr(worker, "list_videos", list_and_delete)
    assert worker.process_next(tmp_path)
    assert not worker.process_next(tmp_path)
    worker.finalize_stopped_jobs(tmp_path, worker.pending_stops(tmp_path))
    with database(tmp_path) as db:
        assert db.execute("SELECT state FROM jobs WHERE id=1").fetchone()[0] == "deleted"
        assert db.execute("SELECT COUNT(*) FROM videos").fetchone()[0] == 0


def test_cancel_playlist_keeps_completed_outputs_and_stops_queued_videos(tmp_path, monkeypatch):
    outputs = tmp_path / "outputs"
    monkeypatch.setenv("DUBBING_OUTPUTS", str(outputs))
    client, token = client_and_token(tmp_path)
    client.post("/jobs", data={"url": "https://youtube.com/playlist?list=PLabc", "token": token})
    monkeypatch.setattr(worker, "list_videos", lambda url: ("Course", [("aaaaaaaaaaa", "One"), ("bbbbbbbbbbb", "Two")]))
    assert worker.process_next(tmp_path)
    output = outputs / "1" / "1"
    output.mkdir(parents=True)
    (output / FILES["video"]).write_bytes(b"completed")
    with database(tmp_path) as db:
        db.execute("UPDATE videos SET state = 'done' WHERE position=1")
    assert b"Cancel job #1" in client.get("/").data
    assert client.post("/jobs/1/cancel").status_code == 403
    client.post("/jobs/1/cancel", data={"token": token})
    assert b"Cancelling" in client.get("/jobs/1").data
    assert not worker.process_next(tmp_path)
    worker.recover_tasks(tmp_path)
    worker.finalize_stopped_jobs(tmp_path, worker.pending_stops(tmp_path))
    assert b"Cancelled" in client.get("/jobs/1").data
    assert b"Cancel job #1" not in client.get("/").data
    assert client.get("/jobs/1/videos/1/video").data == b"completed"
    with database(tmp_path) as db:
        assert [row[0] for row in db.execute("SELECT state FROM videos ORDER BY position")] == ["done", "cancelled"]


@pytest.mark.parametrize("action, terminal_state", [("cancel", "cancelled"), ("delete", "deleted")])
def test_stops_running_worker_without_stopping_other_jobs(tmp_path, monkeypatch, action, terminal_state):
    started = {"/slow-one": Event(), "/slow-two": Event()}
    release = Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in started:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", "4096")
            self.end_headers()
            self.wfile.flush()
            started[self.path].set()
            release.wait(timeout=20)

    monkeypatch.setenv("no_proxy", "127.0.0.1")
    outputs = tmp_path / "outputs"
    monkeypatch.setenv("DUBBING_OUTPUTS", str(outputs))
    client, token = client_and_token(tmp_path)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        origin = f"http://127.0.0.1:{server.server_port}"
        for path in started:
            client.post("/jobs", data={"url": origin + path, "token": token})
        log_path = tmp_path / "worker.log"
        with log_path.open("w") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "dubbing_video.worker"],
                env={**os.environ, "DUBBING_DATA": str(tmp_path), "WORKER_CONCURRENCY": "2"},
                stdout=log, stderr=log,
            )
            try:
                assert all(event.wait(timeout=10) for event in started.values())
                output = outputs / "1" / "1"
                output.mkdir(parents=True)
                (output / FILES["video"]).write_bytes(b"existing file")
                client.post(f"/jobs/1/{action}", data={"token": token})
                response = client.post("/jobs", data={"url": origin + "/missing", "token": token})
                assert response.location == "/jobs/3"
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    with database(tmp_path) as db:
                        states = [row["state"] for row in db.execute("SELECT state FROM jobs ORDER BY id")]
                    if states == [terminal_state, "processing", "failed"]:
                        break
                    assert process.poll() is None, log_path.read_text()
                    time.sleep(0.1)
                assert states == [terminal_state, "processing", "failed"], log_path.read_text()
                assert "Cancelled job 1" in log_path.read_text()
                if action == "delete":
                    assert client.get("/jobs/1").status_code == 404
                    assert not output.parent.exists()
                    assert not video_directory(tmp_path, 1, 1).parent.exists()
                else:
                    assert client.get("/jobs/1").status_code == 200
                    with database(tmp_path) as db:
                        assert db.execute("SELECT state FROM videos WHERE job_id=1").fetchone()[0] == "cancelled"
                    assert not (video_directory(tmp_path, 1, 1) / "incoming").exists()
                assert process.poll() is None
            finally:
                release.set()
                process.terminate()
                process.wait(timeout=10)
                server.shutdown()
                thread.join()


def test_cancel_kills_worker_subprocess_group(tmp_path, monkeypatch, video_http_server):
    import signal

    # A stand-in for a long-running FFmpeg operation lets us verify that
    # cancellation terminates the external process as well as the Python worker.
    (tmp_path / "fixture.mp4").write_bytes(b"video")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    marker = tmp_path / "ffmpeg.pid"
    ffmpeg = bin_dir / "ffmpeg"
    ffmpeg.write_text(
        f"#!{sys.executable}\n"
        "import os, time\n"
        "from pathlib import Path\n"
        "marker = Path(os.environ['TEST_FFMPEG_PID'])\n"
        "temporary = marker.with_suffix('.tmp')\n"
        "temporary.write_text(str(os.getpid()))\n"
        "temporary.replace(marker)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    ffmpeg.chmod(0o755)
    client, token = client_and_token(tmp_path)
    client.post("/jobs", data={"url": video_http_server + "/media", "token": token})

    def running(pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except FileNotFoundError:
            return False

    pid = None
    log_path = tmp_path / "worker.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "dubbing_video.worker"],
            env={**os.environ, "DUBBING_DATA": str(tmp_path), "WORKER_CONCURRENCY": "1",
                 "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"], "TEST_FFMPEG_PID": str(marker)},
            stdout=log, stderr=log,
        )
        try:
            deadline = time.monotonic() + 10
            while not marker.exists() and time.monotonic() < deadline:
                assert process.poll() is None, log_path.read_text()
                time.sleep(0.05)
            assert marker.exists(), log_path.read_text()
            pid = int(marker.read_text())
            assert running(pid)
            client.post("/jobs/1/cancel", data={"token": token})
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                with database(tmp_path) as db:
                    state = db.execute("SELECT state FROM jobs WHERE id=1").fetchone()[0]
                if state == "cancelled" and not running(pid):
                    break
                time.sleep(0.05)
            assert state == "cancelled"
            assert not running(pid), "FFmpeg continued running after job cancellation"
            assert process.poll() is None
        finally:
            process.terminate()
            process.wait(timeout=10)
            if pid is not None and running(pid):
                os.kill(pid, signal.SIGKILL)
