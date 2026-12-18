"""Web entry point for submitting links and retrieving finished dubs."""

import secrets
from pathlib import Path

from flask import Flask, abort, redirect, render_template, request, send_file, session, url_for
from waitress import serve
from werkzeug.utils import secure_filename

from dubbing_video.jobs import (
    ACTIVE, STOPPING, DOWNLOADER_LABELS, FILES, MAX_URL_LENGTH, YOUTUBE_DOWNLOADERS, YOUTUBE_HOSTS,
    data_directory, database, direct_title, initialize, is_youtube_url, output_directory, source_url, video_directory,
)


def create_app(root: Path | None = None) -> Flask:
    root = root if root is not None else data_directory()
    initialize(root)
    app = Flask(__name__)
    app.config.update(SECRET_KEY=secrets.token_bytes(32), MAX_CONTENT_LENGTH=32768, SESSION_COOKIE_SAMESITE="Strict")
    app.jinja_env.globals.update(
        active_states=ACTIVE + STOPPING, cancellable_states=ACTIVE, max_url_length=MAX_URL_LENGTH, is_youtube_url=is_youtube_url,
        youtube_downloaders=YOUTUBE_DOWNLOADERS, downloader_labels=DOWNLOADER_LABELS,
        youtube_hosts=sorted(YOUTUBE_HOSTS),
        labels={"queued": "Queued", "listing": "Reading link", "processing": "In progress",
                "downloading": "Downloading", "dubbing": "Dubbing", "done": "Ready",
                "partial": "Partially ready", "failed": "Failed",
                "cancelling": "Cancelling", "cancelled": "Cancelled", "deleting": "Deleting"},
    )

    @app.before_request
    def check_form():
        if request.method == "POST":
            token = session.get("form_token")
            if not token or not secrets.compare_digest(token.encode(), request.form.get("token", "").encode()):
                abort(403, "Refresh the page and submit the form again.")

    @app.context_processor
    def form_context():
        if "form_token" not in session:
            session["form_token"] = secrets.token_hex(24)
        return {"form_token": session["form_token"]}

    def dashboard(error=None, value="", downloader="yt-dlp"):
        with database(root) as db:
            jobs = db.execute("""
                SELECT j.*, COUNT(v.position) AS total, COUNT(CASE WHEN v.state = 'done' THEN 1 END) AS done
                FROM jobs j LEFT JOIN videos v ON j.id = v.job_id
                WHERE j.state != 'deleted'
                GROUP BY j.id ORDER BY j.id DESC
            """).fetchall()
        return render_template("index.html", jobs=jobs, error=error, value=value, downloader=downloader)

    @app.get("/")
    def index():
        return dashboard()

    @app.get("/health")
    def health():
        return "", 204

    @app.post("/jobs")
    def submit():
        value = request.form.get("url", "")
        downloader = request.form.get("downloader", "yt-dlp")
        try:
            url = source_url(value)
        except ValueError as exc:
            return dashboard(str(exc), value, downloader), 400
        title = direct_title(url)
        if is_youtube_url(url):
            if downloader not in YOUTUBE_DOWNLOADERS:
                return dashboard("Select a supported YouTube downloader.", value), 400
            title = "YouTube playlist" if "/playlist?" in url else "YouTube video"
        else:
            downloader = "direct"
        with database(root) as db:
            # A double submission must not start two paid runs for the same link.
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("""
                SELECT id FROM jobs WHERE url = ? AND downloader = ? AND state IN ('queued', 'listing', 'processing')
            """, (url, downloader)).fetchone()
            if existing:
                job_id = existing["id"]
            else:
                job_id = db.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM jobs").fetchone()[0]
                # Host outputs can survive the removal of the queue volume.
                while output_directory(root, job_id, 1).parent.exists():
                    job_id += 1
                db.execute("INSERT INTO jobs (id, url, title, downloader) VALUES (?, ?, ?, ?)",
                           (job_id, url, title, downloader))
        return redirect(url_for("detail", job_id=job_id), code=303)

    @app.get("/jobs/<int:job_id>")
    def detail(job_id):
        with database(root) as db:
            job = db.execute("SELECT * FROM jobs WHERE id = ? AND state != 'deleted'", (job_id,)).fetchone()
            if job is None:
                abort(404)
            videos = db.execute("SELECT * FROM videos WHERE job_id = ? ORDER BY position", (job_id,)).fetchall()
        return render_template("job.html", job=job, videos=videos)

    @app.post("/jobs/<int:job_id>/retry")
    def retry(job_id):
        with database(root) as db:
            changed = db.execute("""
                UPDATE jobs SET state = 'queued', error = NULL
                WHERE id = ? AND state IN ('failed', 'partial')
            """, (job_id,)).rowcount
            if changed:
                db.execute("UPDATE videos SET state = 'queued', error = NULL WHERE job_id = ? AND state = 'failed'",
                           (job_id,))
        return redirect(url_for("detail", job_id=job_id), code=303)

    @app.post("/jobs/<int:job_id>/delete")
    def delete_job(job_id):
        with database(root) as db:
            # Keep the ID reserved so in-flight workers and old output folders
            # cannot accidentally be associated with a newly submitted job.
            changed = db.execute("""
                UPDATE jobs SET state = 'deleting', error = NULL
                WHERE id = ? AND state NOT IN ('deleted', 'deleting')
            """, (job_id,)).rowcount
            if changed:
                cancel_remaining_videos(db, job_id)
        return redirect(url_for("index"), code=303)

    @app.post("/jobs/<int:job_id>/cancel")
    def cancel_job(job_id):
        with database(root) as db:
            changed = db.execute("""
                UPDATE jobs SET state = 'cancelling', error = NULL
                WHERE id = ? AND state IN ('queued', 'listing', 'processing')
            """, (job_id,)).rowcount
            if changed:
                cancel_remaining_videos(db, job_id)
        return redirect(url_for("index"), code=303)

    def cancel_remaining_videos(db, job_id):
        db.execute("""
            UPDATE videos SET state = 'cancelled'
            WHERE job_id = ? AND state IN ('queued', 'downloading', 'dubbing')
        """, (job_id,))

    @app.get("/jobs/<int:job_id>/videos/<int:position>/<kind>")
    def artifact(job_id, position, kind):
        if kind not in FILES:
            abort(404)
        with database(root) as db:
            video = db.execute("""
                SELECT v.* FROM videos v JOIN jobs j ON j.id = v.job_id
                WHERE v.job_id = ? AND v.position = ? AND v.state = 'done'
                    AND j.state NOT IN ('deleting', 'deleted')
            """, (job_id, position)).fetchone()
        path = output_directory(root, job_id, position) / FILES[kind]
        if not path.is_file():
            path = video_directory(root, job_id, position) / FILES[kind]
        if video is None or not path.is_file():
            abort(404)
        stem = secure_filename(video["title"])[:120] or video["youtube_id"] or f"video-{position}"
        return send_file(path, as_attachment=True, download_name=stem + FILES[kind].removeprefix("lecture"))

    return app


if __name__ == "__main__":
    serve(create_app(), host="0.0.0.0", port=8000, max_request_body_size=32768)
