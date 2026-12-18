# Dubbing Video — Persian University Lecture Dubbing Pipeline

> **Language / زبان:** [English](#english) | [فارسی](#persian)

---

<a id="english"></a>

## English

A clean, resumable pipeline for dubbing **long university lecture videos** into **natural, academic Persian** using **Gemini 4 Live** (`gemini-4-live`, default) over WebSockets, or an optional two-stage **Gemini 4 + Gemini 3.8 TTS** (`--mode tts`) workflow.

### Why this pipeline (instead of word-by-word or Live Translate)?

University lectures are packed with equations, slides, diagrams, and domain terminology where literal word-by-word translation breaks down. This pipeline:

1. **Chunks long videos at natural pauses** — Uses `ffmpeg silencedetect` to split multi-hour lectures into ~5-minute chunks and 6–20s pedagogical speech spans so sessions never hit limits or drift out of sync.
2. **Sees slides/whiteboards + hears the lecturer** — Sends slide/board JPEG frames alongside 16 kHz PCM audio to `gemini-4-live` (or full chunk clips to `gemini-4-hydrogen` in `--mode tts`), adapting whole concepts into **fluent Iranian academic Persian** (*فارسی علمی و روان دانشگاهی*) and keeping standard English technical terms natural.
3. **Maintains lecture-wide continuity** — Passes rolling context summaries across chunks (plus an evolving terminology glossary in `--mode tts`).
4. **Fits Persian audio to the video timeline** — Aligns segments with breathing room, applies gentle pitch-preserving `atempo` adjustment (capped at `1.28x`), and automatically condenses overly long segments instead of rushing speech.
5. **Resumes from disk cache** — Checkpoints chunk plans, transcripts, and WAV clips inside `--workdir`, so interrupted runs pick up right where they left off.
6. **Generates study extras** — Produces Persian subtitles (`.fa.srt`, also embedded as a soft subtitle track) and bilingual lecture notes (`.notes.md`) alongside the lossless-video `.fa.mp4` (`-c:v copy`).

### Requirements

- **Python** 3.12+
- **`ffmpeg`** and **`ffprobe`** available on `PATH`
- A **`GEMINI_API_KEY`** (set via environment variable or `.env`)

### Deploy the video dubbing web interface on a server

The server needs Docker Engine, the Compose plugin, and a Gemini API key. Compose builds and starts the web app, the download and dubbing worker, and nginx. Create the settings file in the repository on the server.

```bash
cp -n .env.example .env
chmod 600 .env
```

Set `GEMINI_API_KEY` and `WEB_PASSWORD` in `.env`. The login name defaults to `admin`. Change `WEB_USER` to choose another. Single-quote passwords containing dollar signs or spaces, then start the stack.

To enable VidKraken, fill in `VIDKRAKEN_API_KEY` in the same file with the key from your VidKraken dashboard. yt-dlp and direct downloads work with this setting empty.

```bash
docker compose up -d --build --wait
```

On a Linux host that reaches YouTube through a local HTTP proxy, add `COMPOSE_FILE=compose.yaml:compose.proxy.yaml` to `.env` before starting the stack. The worker can then reach the host's loopback proxy and inherits `HTTP_PROXY` and `HTTPS_PROXY` from your shell or `.env`. For example, if your proxy listens on port 10808, set both to `http://127.0.0.1:10808`.

Open [Dubbing Studio](http://127.0.0.1:8080), sign in, paste a video link, and select **Start dubbing**. A YouTube watch, Shorts, or share link submits one video, including when it contains a playlist parameter. To submit the whole playlist, use its `youtube.com/playlist?list=…` link.

You can also paste direct HTTP or HTTPS video download URLs from other hosts, including signed URLs supplied by cloud storage. The link must return a downloadable video file when fetched by the server. HTTP redirects are supported. The worker downloads the file, prepares it as an MP4 with FFmpeg, and runs the same dubbing pipeline and queue as YouTube videos.

The worker downloads YouTube videos with yt-dlp and runs the project's default Persian Live pipeline. The image includes FFmpeg, ffprobe, Deno, and the matching yt-dlp JavaScript scripts. [yt-dlp](https://github.com/yt-dlp/yt-dlp) · [yt-dlp runtime requirements](https://github.com/yt-dlp/yt-dlp/wiki/EJS) · [FFmpeg binaries](https://github.com/wader/static-ffmpeg)

Select **VidKraken** in the YouTube downloader dropdown to request a video through its API instead. The worker requests 1080p MP4 (or the best lower resolution available), polls the download job, and fetches the resulting media URL. yt-dlp still lists the entries of playlists, and VidKraken downloads each individual video. The selected service is saved with the job so queued jobs and retries use the same downloader. VidKraken uses your account's download allowance. Restarted workers resume saved remote downloads, and deleting a local job stops local processing while an already submitted remote download may still finish. [VidKraken download API](https://vidkraken.com/docs/endpoint/tag/download)

The persistent SQLite queue manages individual videos across submitted jobs. By default, two isolated worker processes run concurrently, including videos from the same playlist. Set `WORKER_CONCURRENCY` in `.env` to adjust the number according to server capacity and Gemini API limits. Playlists are displayed in their original order.

The job page updates automatically and offers the MP4, SRT, and lecture notes as each video finishes. You can close the browser while it runs. A failed video leaves the rest of the playlist running. Select **Retry failed videos** to queue the unfinished entries again.

Use **Cancel** on an active job to stop its downloads, dubbing processes, and remaining queued videos. The job stays in the queue with its completed results available. Use **Delete** to stop any remaining work and permanently remove the job's output directory, downloaded source files, and processing cache. A job displays `Cancelling` or `Deleting` until the worker has finished the requested operation. Pending operations resume after a server restart.

Only nginx publishes a host port. It listens on port 8080 inside its container and defaults to port 8080 on the server, leaving server ports 80 and 443 available for existing services. HTTP Basic authentication covers the form, job pages, and file downloads. The default address is loopback. For remote access, use an SSH tunnel or an HTTPS reverse proxy. Set `WEB_BIND_ADDRESS` to a specific server IP if a reverse proxy on another machine needs to reach nginx. Set `WEB_PORT` in `.env` to choose another host port. [nginx HTTP Basic authentication](https://nginx.org/en/docs/http/ngx_http_auth_basic_module.html)

For a public domain, configure the existing HTTPS reverse proxy to forward to nginx using HTTP. A proxy running on the server host can use `http://127.0.0.1:8080`. A proxy in Docker can use `http://nginx:8080` if both containers share a Docker network. Use `/healthz` as the health check path. It returns HTTP 204 if the app is reachable. Requests to the login-protected homepage return HTTP 401 until valid credentials are supplied.

For SSH access, run this from your computer and open `http://127.0.0.1:8080` in your browser.

```bash
ssh -N -L 8080:127.0.0.1:8080 user@server
```

The server's `outputs/` folder contains dubbed MP4s, subtitles, and lecture notes at `outputs/<job_id>/<video_position>/`. Docker creates the folder and sets its ownership for the worker automatically. Files remain in the host folder when the containers are removed. Existing completed results in the Docker volume are copied into the new folder when the worker starts.

The SQLite queue and temporary processing files live in the `dubbing-data` Docker volume. Queue reservations are atomic, so concurrent workers claim different videos. After a restart the worker skips finished videos and requeues interrupted tasks. Completed videos retain their outputs and release temporary media. The first command below shows worker errors. The second stops the services and preserves the results.

```bash
docker compose logs --tail=100 worker
docker compose down
```

To run the web integration tests locally, use `uv sync --extra web` followed by `uv run --extra web pytest`.

### Installation

#### Using `pip` (standard `venv`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

*(Without editable install: `pip install -r requirements.txt` and run via `PYTHONPATH=src python -m dubbing_video ...`.)*

#### Using `uv`

```bash
uv sync
```

### Quick Start

```bash
export GEMINI_API_KEY="your-api-key"

# 1. Preview silence-aligned chunks without calling Gemini
dubbing-video lecture.mp4 --dry-run-plan

# 2. Dub a lecture using Gemini 4 Live (default)
dubbing-video lecture.mp4 --topic "Signals and Systems"

# 3. Dub an entire folder of lectures one by one with progress bars
dubbing-video ./lectures/ --topic "Signals and Systems"

#    Or scan subdirectories and write outputs into a separate folder
dubbing-video ./lectures/ -r -o ./dubbed_lectures/ --topic "Signals and Systems"

# 4. Deeper reasoning for math/code-heavy lectures + faint original audio
dubbing-video lecture.mp4 \
  -o lecture_fa.mp4 \
  --topic "Linear Algebra" \
  --thinking-level LOW \
  --original-volume 0.06 \
  --voice Charon
```

#### Two-Stage TTS Mode (`--mode tts`)

Uses `gemini-4-hydrogen` (video+audio script adaptation) + `gemini-3.8-flash-tts` (studio Persian TTS), including support for custom voice design:

```bash
dubbing-video lecture.mp4 \
  --mode tts \
  --topic "Operating Systems" \
  --video-resolution high \
  --design-voice "Warm, articulate Iranian university professor in his 40s, clear baritone"
```

### Key CLI Options

| Flag | Default | Description |
|---|---|---|
| `--mode` | `live` | `live` (`gemini-4-live` WebSockets) or `tts` (`gemini-4-hydrogen` + `gemini-3.8-flash-tts`) |
| `--live-model` | `gemini-4-live` | Live API model (`gemini-4-live`, `gemini-3.8-live`, etc.) |
| `--thinking-level` | `MINIMAL` | Reasoning depth in Live mode (`MINIMAL`, `LOW`, `MEDIUM`, `HIGH`) |
| `--no-video-frames` | `false` | Send audio only (skip slide JPEG frames) in Live mode |
| `--topic` | `""` | Course/subject hint to anchor academic Persian terminology |
| `--voice` | `Charon` | Prebuilt voice name or custom `voice_*` ID (`--list-voices` to browse) |
| `--chunk-minutes` | `5.0` | Target chunk size in minutes for long videos |
| `--original-volume` | `0.0` | Original lecturer audio mix level (`0.0` = muted, e.g. `0.06` = faint ambient) |
| `--max-speedup` | `1.28` | Max gentle `atempo` speedup before condensing overflowing segments |
| `--workdir` | `.dub_work_<name>` | Cache directory for resumable execution |
| `-r`, `--recursive` | `false` | Discover videos recursively when input is a directory |
| `--overwrite` | `false` | Re-dub videos in directory mode even if `.fa.mp4` already exists |
| `--stop-on-error` | `false` | Stop directory batch run immediately on first failure |
| `--no-progress` | `false` | Disable `tqdm` progress bars |
| `--dry-run-plan` | `false` | Probe video(s) and print chunk plan without making API calls |

### Outputs

For `lecture.mp4`:
- `lecture.fa.mp4` — Original full-resolution video (`-c:v copy`) with Persian dubbed audio and embedded Persian soft subtitles
- `lecture.fa.srt` — Persian SRT subtitle file
- `lecture.notes.md` — Bilingual lecture script, section summaries, and glossary
- `.dub_work_lecture/` — Cached intermediate chunks, metadata, and WAV clips for resume

### Running Tests

```bash
pip install pytest
pytest -v
```

---

<a id="persian"></a>

<div dir="rtl" align="right">

## فارسی (Persian)

یک پایپ‌لاین ساده، ماژولار و **قابل ادامه (Resumable)** برای **دوبله ویدیوهای طولانی کلاس‌ها و دروس دانشگاهی** به **فارسی علمی و روان** با استفاده از مدل **Gemini 4 Live** (`gemini-4-live` به‌صورت پیش‌فرض) از طریق WebSocket، یا حالت دومرحله‌ای **Gemini 4 + Gemini 3.8 TTS** (`--mode tts`).

### چرا این پایپ‌لاین (به جای ترجمه کلمه‌به‌کلمه یا Live Translate)؟

در تدریس‌های دانشگاهی پر از فرمول، اسلاید، نمودار و اصطلاحات تخصصی، ترجمه تحت‌اللفظی و کلمه‌به‌کلمه مفهوم را خراب می‌کند. این ابزار:

1. **تقسیم هوشمند ویدیوهای طولانی در مکث‌های طبیعی** — با استفاده از `ffmpeg silencedetect`، ویدیوهای چندساعته را به بخش‌های حدوداً ۵ دقیقه‌ای و بازه‌های گفتاری ۶ تا ۲۰ ثانیه‌ای می‌شکند تا همگام‌سازی صدا و تصویر حفظ شود.
2. **دیدن اسلایدها و تخته هم‌زمان با شنیدن صدای استاد** — فریم‌های JPEG اسلایدها و تخته را همراه با صدای ۱۶ کیلوهرتزی به `gemini-4-live` می‌فرستد تا کل مفهوم به **فارسی علمی، روان و دانشگاهی** بازآفرینی شود و اصطلاحات رایج انگلیسی (مثل `Gradient Descent` یا `Pipeline`) به‌شکل طبیعی حفظ شوند.
3. **حفظ پیوستگی در کل جلسه درس** — خلاصه متنی بخش‌های قبلی (و در حالت `tts` واژه‌نامه تخصصی درس) را بین بخش‌ها منتقل می‌کند تا اصطلاحات در طول ویدیو یکدست بمانند.
4. **تنظیم دقیق زمان‌بندی بدون شتاب‌زدگی** — برای هر بخش پنجره زمانی طبیعی در نظر می‌گیرد، در صورت نیاز سرعت را بسیار ملایم و بدون تغییر تُن صدا تنظیم می‌کند (حداکثر `1.28x`) و اگر بخشی خیلی طولانی شد، آن را خودکار خلاصه‌تر بیان می‌کند.
5. **ذخیره و قابلیت ادامه (Resume)** — تمام مراحل (تقسیم‌بندی، متن‌ها و فایل‌های صوتی) در `--workdir` ذخیره می‌شوند تا در صورت قطع اینترنت یا توقف، از همان نقطه ادامه یابد.
6. **خروجی‌های کمک‌آموزشی** — علاوه‌بر ویدیوی دوبله‌شده با کیفیت اصلی تصویر (`-c:v copy`)، فایل زیرنویس فارسی (`.fa.srt`) و جزوه دوزبانه درس (`.notes.md`) را هم تولید می‌کند.

### پیش‌نیازها

- **Python 3.12** یا جدیدتر
- نصب بودن **`ffmpeg`** و **`ffprobe`** در سیستم (`PATH`)
- کلید API جمینای (**`GEMINI_API_KEY`**) در متغیر محیطی یا فایل `.env`

### رابط وب دوبله با Docker

فایل `.env.example` را در `.env` کپی کنید و مقدار `GEMINI_API_KEY` و `WEB_PASSWORD` را وارد کنید. با اجرای `docker compose up -d --build --wait`، [رابط وب](http://127.0.0.1:8080) در دسترس است. نام کاربری پیش‌فرض `admin` است. لینک ویدیو یا صفحهٔ فهرست پخش یوتیوب یا لینک مستقیم دانلود فایل ویدیو را وارد کنید. با پایان دوبلهٔ هر ویدیو، فایل MP4، زیرنویس و جزوهٔ آن برای دانلود آماده می‌شوند.

### نصب

#### نصب با `pip` (محیط مجازی استاندارد پایتون)

</div>

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

<div dir="rtl" align="right">

*(یا بدون نصب پکیج: `pip install -r requirements.txt` و اجرا با `PYTHONPATH=src python -m dubbing_video ...`)*

#### نصب با `uv`

</div>

```bash
uv sync
```

<div dir="rtl" align="right">

### شروع سریع

</div>

```bash
export GEMINI_API_KEY="your-api-key"

# ۱. مشاهده زمان‌بندی بخش‌ها بدون فراخوانی API
dubbing-video lecture.mp4 --dry-run-plan

# ۲. دوبله ویدیوی درس با Gemini 4 Live (حالت پیش‌فرض)
dubbing-video lecture.mp4 --topic "Signals and Systems"

# ۳. دوبله تمام ویدیوهای یک پوشه یکی‌یکی به همراه نوار پیشرفت (Progress Bar)
dubbing-video ./lectures/ --topic "Signals and Systems"

#    یا پیمایش زیرپوشه‌ها و ذخیره خروجی‌ها در یک پوشه جداگانه
dubbing-video ./lectures/ -r -o ./dubbed_lectures/ --topic "Signals and Systems"

# ۴. با استدلال بیشتر برای مباحث ریاضی/کد و صدای خیلی ملایمِ استاد اصلی در پس‌زمینه
dubbing-video lecture.mp4 \
  -o lecture_fa.mp4 \
  --topic "Linear Algebra" \
  --thinking-level LOW \
  --original-volume 0.06 \
  --voice Charon
```

<div dir="rtl" align="right">

#### حالت دومرحله‌ای TTS (`--mode tts`)

در این حالت ابتدا `gemini-4-hydrogen` کل بخش را به‌صورت ساختاریافته به فارسی علمی تبدیل می‌کند و سپس `gemini-3.8-flash-tts` آن را با قابلیت طراحی صدای اختصاصی می‌خواند:

</div>

```bash
dubbing-video lecture.mp4 \
  --mode tts \
  --topic "Operating Systems" \
  --video-resolution high \
  --design-voice "Warm, articulate Iranian university professor in his 40s, clear baritone"
```

<div dir="rtl" align="right">

### گزینه‌های مهم خط فرمان

| گزینه | پیش‌فرض | توضیح |
|---|---|---|
| `--mode` | `live` | انتخاب موتور دوبله: `live` (Gemini 4 Live) یا `tts` (دو مرحله‌ای با Gemini 3.8 TTS) |
| `--live-model` | `gemini-4-live` | نام مدل در حالت `live` |
| `--thinking-level` | `MINIMAL` | عمق استدلال مدل در حالت `live` (`MINIMAL`، `LOW`، `MEDIUM`، `HIGH`) |
| `--no-video-frames` | `false` | ارسال فقط صدا بدون فریم‌های اسلاید در حالت `live` |
| `--topic` | `""` | موضوع درس برای دقت بیشتر در اصطلاحات تخصصی |
| `--voice` | `Charon` | نام صدای گوینده یا شناسه صدای سفارشی (مشاهده لیست با `--list-voices`) |
| `--chunk-minutes` | `5.0` | طول تقریبی هر بخش برای ویدیوهای طولانی (برحسب دقیقه) |
| `--original-volume` | `0.0` | میزان صدای اصلی استاد در پس‌زمینه (`0.0` = بی‌صدا، مثلاً `0.06` = بسیار ملایم) |
| `--max-speedup` | `1.28` | حداکثر افزایش سرعت ملایم قبل از خلاصه‌سازی جملات طولانی |
| `--workdir` | `.dub_work_<name>` | پوشه کش برای ادامه خودکار در صورت توقف |
| `-r`, `--recursive` | `false` | جستجوی بازگشتی در زیرپوشه‌ها هنگام دادن مسیر پوشه |
| `--overwrite` | `false` | دوبله مجدد ویدیوها در حالت پوشه‌ای حتی اگر `.fa.mp4` موجود باشد |
| `--stop-on-error` | `false` | توقف فوری اجرای پوشه‌ای در صورت بروز خطا در یکی از ویدیوها |
| `--no-progress` | `false` | غیرفعال کردن نوار پیشرفت `tqdm` |
| `--dry-run-plan` | `false` | نمایش برنامه برش ویدیو(ها) بدون مصرف API |

### فایل‌های خروجی

برای فایل ورودی `lecture.mp4`:
- `lecture.fa.mp4` — ویدیوی نهایی با کیفیت تصویر اصلی (بدون افت کیفیت) به همراه صدای فارسی و زیرنویس داخلی
- `lecture.fa.srt` — فایل زیرنویس فارسی
- `lecture.notes.md` — جزوه متنی شامل خلاصه بخش‌ها و متن کامل دوبله
- `.dub_work_lecture/` — فایل‌های موقت کش‌شده برای ادامه سریع‌تر در اجراهای بعدی

### اجرای تست‌ها

</div>

```bash
pip install pytest
pytest -v
```
