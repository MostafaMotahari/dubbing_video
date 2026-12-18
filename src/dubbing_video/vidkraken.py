"""VidKraken's asynchronous YouTube download API."""

import json
import os
import re
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

from dubbing_video.jobs import VIDEO_ID, SourceError, source_url


API_URL = "https://vidkraken.com/api/v2"
POLL_INTERVAL = 5
POLL_TIMEOUT = 2 * 60 * 60


class VidKrakenHTTPError(SourceError):
    def __init__(self, status: int):
        self.status = status
        messages = {
            400: "VidKraken rejected the video or download parameters.",
            401: "VidKraken rejected the API key. Check VIDKRAKEN_API_KEY in .env.",
            403: "VidKraken's account usage limit was reached.",
            404: "VidKraken could not find the video or download job.",
            409: "VidKraken is still processing the download request. Retry shortly.",
            429: "VidKraken has too many pending downloads. Retry shortly.",
        }
        super().__init__(messages.get(status, f"VidKraken returned HTTP {status}."))


class NoAPIRedirects(HTTPRedirectHandler):
    """Keep the API bearer token on the configured API origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def api_request(api_key: str, path: str, payload: dict | None = None, idempotency_key: str | None = None) -> dict:
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    request = Request(API_URL + path, data=data, headers=headers)
    opener = build_opener(NoAPIRedirects())
    for attempt in range(3):
        delay = 2 ** attempt
        try:
            with opener.open(request, timeout=60) as response:
                result = json.load(response)
            if not isinstance(result, dict):
                raise SourceError("VidKraken returned an invalid response.")
            return result
        except HTTPError as exc:
            exc.close()
            if exc.code not in {408, 409, 429, 500, 502, 503, 504} or attempt == 2:
                raise VidKrakenHTTPError(exc.code) from None
            retry_after = exc.headers.get("Retry-After", "")
            if retry_after.isdecimal():
                delay = min(60, max(delay, int(retry_after)))
        except (URLError, HTTPException, ConnectionError, TimeoutError):
            if attempt == 2:
                raise SourceError("Could not reach VidKraken. Retry the job.") from None
        except ValueError:
            raise SourceError("VidKraken returned an invalid response.") from None
        time.sleep(delay)


def save_checkpoint(path: Path, checkpoint: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(checkpoint), encoding="utf-8")
    temporary.replace(path)


def ready_download(video_id: str, checkpoint_path: Path) -> tuple[str, str]:
    """Resume or submit a download job and poll for its final media URL."""
    if not VIDEO_ID.fullmatch(video_id):
        raise SourceError("YouTube did not provide a video ID for this entry.")
    api_key = os.environ.get("VIDKRAKEN_API_KEY", "").strip()
    if not api_key:
        raise SourceError("Set VIDKRAKEN_API_KEY in .env and restart the worker.")

    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    else:
        checkpoint = {"idempotency_key": uuid4().hex}
        save_checkpoint(checkpoint_path, checkpoint)

    if "job_id" not in checkpoint:
        try:
            submitted = api_request(api_key, "/download", {
                "url": f"https://www.youtube.com/watch?v={video_id}", "format": "1080",
            }, checkpoint["idempotency_key"])
        except VidKrakenHTTPError as exc:
            if exc.status in {400, 401, 403, 404, 422}:
                checkpoint_path.unlink(missing_ok=True)
            raise
        job_id = submitted.get("jobId")
        if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,255}", job_id):
            raise SourceError("VidKraken did not return a valid download job ID.")
        checkpoint.update(job_id=job_id, title=submitted.get("title") or video_id)
        save_checkpoint(checkpoint_path, checkpoint)

    job_id = checkpoint["job_id"]
    if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,255}", job_id):
        raise SourceError("The saved VidKraken download job ID is invalid.")
    deadline = time.monotonic() + POLL_TIMEOUT
    while time.monotonic() < deadline:
        try:
            result = api_request(api_key, f"/download/{job_id}")
        except VidKrakenHTTPError as exc:
            if exc.status == 404:
                checkpoint_path.unlink(missing_ok=True)
                raise SourceError("VidKraken's saved download job expired. Retry to submit it again.") from None
            raise
        status = result.get("status")
        if status == "COMPLETED":
            url = result.get("downloadUrl")
            if not isinstance(url, str):
                raise SourceError("VidKraken completed the job without a download URL.")
            try:
                url = source_url(url)
            except ValueError:
                raise SourceError("VidKraken returned an invalid download URL.") from None
            return result.get("title") or checkpoint["title"], url
        if status == "FAILED":
            checkpoint_path.unlink(missing_ok=True)
            reason = result.get("errorCode") or "UNKNOWN_ERROR"
            raise SourceError(f"VidKraken download failed ({str(reason)[:100]}).")
        if status not in {"IN_QUEUE", "IN_PROGRESS"}:
            raise SourceError("VidKraken returned an unknown download status.")
        time.sleep(POLL_INTERVAL)
    raise SourceError("VidKraken is still processing the video. Retry to resume polling.")
