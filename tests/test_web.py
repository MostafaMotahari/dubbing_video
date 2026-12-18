"""Exercise the web queue, downloader handoff, recovery, and published artifacts."""

import json
import re
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

pytest.importorskip("flask", reason="install the web extra to exercise the web interface")
from dubbing_video import worker
from dubbing_video.config import ChunkScript, DubSegment
from dubbing_video.jobs import FILES, database, video_directory, youtube_url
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
    for url in ["https://example.org", "https://youtube.com@localhost/watch?v=abc12345_-A",
                "https://youtube.com/redirect?q=https://example.org", "file:///tmp/a", "youtube.com/playlist"]:
        assert client.post("/jobs", data={"token": token, "url": url}).status_code == 400
    assert not worker.process_next(tmp_path)


def test_web_to_dubbed_files(tmp_path, monkeypatch):
    outputs = tmp_path / "host-outputs"
    monkeypatch.setenv("DUBBING_OUTPUTS", str(outputs))
    # Feed yt-dlp a local metadata fixture and a real MP4, avoiding calls to YouTube.
    src = tmp_path / "fixture.mp4"
    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=s=160x90:d=2",
        "-f", "lavfi", "-i", "sine=duration=2", "-c:v", "libx264", "-c:a", "aac", str(src),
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
    response = client.post("/jobs", data={"url": "https://youtu.be/abc12345_-A", "token": token})
    assert response.status_code == 303
    duplicate = client.post("/jobs", data={"url": "www.youtube.com/watch?v=abc12345_-A", "token": token})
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


def test_playlist_partial_failure_and_restart(tmp_path, monkeypatch):
    client, token = client_and_token(tmp_path)
    playlist = "https://www.youtube.com/playlist?list=PLabc"
    client.post("/jobs", data={"url": playlist + "&si=ignored", "token": token})
    ids = ["aaaaaaaaaaa", "bbbbbbbbbbb", "ccccccccccc"]

    def flat_playlist(*args):
        assert args == ("--flat-playlist", "--dump-single-json", "--", playlist)
        return {"title": "<Course>", "entries": [{"id": item, "title": item} for item in ids]}

    monkeypatch.setattr(worker, "yt_dlp", flat_playlist)
    seen = []

    def process(root, job, video):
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
