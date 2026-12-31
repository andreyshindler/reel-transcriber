"""Telegram bot: send a video or a link to one, get a transcript or a voice message."""

import asyncio
import contextlib
import io
import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple

import yt_dlp
from faster_whisper import WhisperModel
from telegram import (
    Document,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    MessageEntity,
    Update,
    Video,
    VideoNote,
)
from telegram.constants import ChatType, FileSizeLimit
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO
)
# httpx logs every request URL at INFO, and Telegram URLs contain the bot token.
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("reel-transcriber")

DEFAULT_MODEL = "ivrit-ai/whisper-large-v3-turbo-ct2"
MAX_MESSAGE_CHARS = 3500
COOKIES_FILE = Path(os.getenv("COOKIES_FILE", "/app/cookies.txt"))
URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
# Facebook titles start with counters: "22K views · 464 reactions | Real title"
COUNTERS_RE = re.compile(
    r"^(?:[\d.,]+[KMB]?\s+(?:views?|reactions?|comments?|shares?)\s*[·|]\s*)+", re.I
)
LOGIN_HINTS = ("login", "log in", "sign in", "cookies", "rate-limit", "empty media")

TRANSCRIPT = "transcript"
VOICE = "voice"
TRACK = "track"
CHOICES = InlineKeyboardMarkup(
    [
        [InlineKeyboardButton("📝 תמלול", callback_data=TRANSCRIPT)],
        [
            InlineKeyboardButton("🎙 הודעה קולית", callback_data=VOICE),
            InlineKeyboardButton("🎧 נגן", callback_data=TRACK),
        ],
    ]
)

MAX_UPLOAD_BYTES = int(FileSizeLimit.FILESIZE_UPLOAD)

# Transcription uses all the CPU the bot has, so only one runs at a time.
job_lock = asyncio.Lock()


class UserError(Exception):
    """A failure whose text is shown to the user as is."""


class Audio(NamedTuple):
    path: Path
    title: str | None = None
    author: str | None = None


class AudioFormat(NamedTuple):
    suffix: str
    codec: tuple[str, ...]
    # The lowest bitrate is where speech is still clear. Music suffers earlier.
    min_bitrate: int
    max_bitrate: int


# Telegram shows Ogg/Opus as a voice message, and M4A in its music player, which
# has a seek bar.
FORMATS = {
    VOICE: AudioFormat(
        ".ogg",
        # Plain VBR can overshoot the bitrate by more than pick_bitrate allows for.
        ("-c:a", "libopus", "-vbr", "constrained", "-compression_level", "5"),
        16_000,
        64_000,
    ),
    TRACK: AudioFormat(
        ".m4a", ("-c:a", "aac", "-movflags", "+faststart"), 24_000, 96_000
    ),
}


def parse_user_ids(raw: str) -> frozenset[int]:
    return frozenset(int(part) for part in re.split(r"[,\s]+", raw) if part)


ALLOWED_USER_IDS = parse_user_ids(os.getenv("ALLOWED_USER_IDS", ""))


def find_url(message: Message) -> str | None:
    """Return the first link in a message, including links hidden behind text."""
    text = message.text or message.caption or ""
    if match := URL_RE.search(text):
        return match.group().rstrip(".,;:!?)]}")
    for entity in (*message.entities, *message.caption_entities):
        if entity.type == MessageEntity.TEXT_LINK:
            return entity.url
    return None


def find_video(message: Message) -> Video | VideoNote | Document | None:
    document = message.document
    if document and not (document.mime_type or "").startswith("video/"):
        document = None
    return message.video or message.video_note or document


def is_too_big(video: Video | VideoNote | Document) -> bool:
    return (video.file_size or 0) > FileSizeLimit.FILESIZE_DOWNLOAD


def download_audio(url: str, workdir: Path) -> Audio:
    options = {
        "format": "bestaudio/best",
        "outtmpl": str(workdir / "audio.%(ext)s"),
        "noplaylist": True,
        # A profile, playlist or carousel link must not download everything.
        "playlist_items": "1",
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "mp3"}],
        "quiet": True,
        "noprogress": True,
        "logger": logging.getLogger("yt-dlp"),
    }
    # yt-dlp rejects an empty cookies file and writes back to it on exit, so give
    # it a private copy of the read-only mount, and only when it has content.
    if COOKIES_FILE.is_file() and COOKIES_FILE.stat().st_size:
        cookies = workdir / "cookies.txt"
        shutil.copyfile(COOKIES_FILE, cookies)
        options["cookiefile"] = str(cookies)

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)

    audio = workdir / "audio.mp3"
    if not audio.exists():
        raise yt_dlp.utils.DownloadError("No video or audio found at this link")
    if info.get("entries"):  # the one item taken from a playlist or carousel
        info = info["entries"][0]
    title = COUNTERS_RE.sub("", info.get("title") or "")
    return Audio(audio, title, info.get("uploader"))


async def download_video(video: Video | VideoNote | Document, workdir: Path) -> Audio:
    file = await video.get_file(read_timeout=60)
    path = await file.download_to_drive(workdir / "video", read_timeout=60)
    return Audio(path, Path(getattr(video, "file_name", None) or "").stem)


def check_has_audio(path: Path) -> None:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a"]
        + ["-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
    )
    if probe.returncode:
        raise UserError("לא הצלחתי לקרוא את הקובץ הזה.")
    if not probe.stdout.strip():
        raise UserError("אין פסקול בסרטון הזה.")


def get_duration(path: Path) -> float | None:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration"]
        + ["-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
    )
    try:
        return float(probe.stdout)
    except ValueError:  # some files don't state their duration
        return None


def pick_bitrate(audio_format: AudioFormat, seconds: float | None) -> int:
    """Pick the best bitrate that keeps the file within Telegram's limit."""
    if not seconds:
        return audio_format.max_bitrate
    # Leave 10% for the container and for bitrate swings.
    fits = int(MAX_UPLOAD_BYTES * 8 * 0.9 / seconds)
    if fits < audio_format.min_bitrate:
        raise UserError("ההקלטה ארוכה מדי לטלגרם: גם באיכות נמוכה היא מעל 50MB.")
    return min(fits, audio_format.max_bitrate)


def convert(source: Path, workdir: Path, choice: str) -> Path:
    audio_format = FORMATS[choice]
    bitrate = pick_bitrate(audio_format, get_duration(source))
    output = workdir / f"output{audio_format.suffix}"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(source)]
        + ["-vn", "-map_metadata", "-1", *audio_format.codec]
        + ["-b:a", str(bitrate), "-ac", "1", str(output)],
        check=True,
    )
    size = output.stat().st_size
    log.info("Made %s: %.1f MB at %d kbps", choice, size / 1e6, bitrate // 1000)
    if size > MAX_UPLOAD_BYTES:
        raise UserError("ההקלטה גדולה מדי לטלגרם (מעל 50MB).")
    return output


def transcribe(model: WhisperModel, audio: Path) -> str:
    segments, info = model.transcribe(
        str(audio),
        language=os.getenv("WHISPER_LANGUAGE") or None,
        beam_size=5,
        vad_filter=True,
    )
    # segments is a generator: the transcription itself happens in this join.
    text = " ".join(segment.text.strip() for segment in segments).strip()
    log.info("Transcribed %.0fs of audio (%s)", info.duration, info.language)
    return text


def download_error_text(error: Exception) -> str:
    reason = re.sub(r"\x1b\[[0-9;]*m", "", str(error)).removeprefix("ERROR: ")
    text = f"לא הצלחתי להוריד את הקישור.\n\n{reason[:500]}"
    if any(hint in reason.lower() for hint in LOGIN_HINTS):
        text += "\n\nהאתר דורש התחברות. צריך לעדכן את cookies.txt (הסבר ב-README)."
    return text


async def send_transcript(message: Message, text: str) -> None:
    if not text:
        await message.reply_text("לא נמצא דיבור בסרטון.")
    elif len(text) <= MAX_MESSAGE_CHARS:
        await message.reply_text(text)
    else:
        await message.reply_document(
            io.BytesIO(text.encode("utf-8")), filename="transcript.txt"
        )


async def send_audio(message: Message, choice: str, audio: Audio) -> None:
    # Without a duration, Telegram can show a long recording as 0:00.
    duration = round(get_duration(audio.path) or 0) or None
    timeouts = {"write_timeout": 120, "read_timeout": 60}
    if choice == VOICE:
        await message.reply_voice(audio.path, duration=duration, **timeouts)
        return
    title = audio.title or "הקלטה"
    await message.reply_audio(
        audio.path,
        title=title[:100],
        performer=audio.author,
        filename=f"{title[:60]}.m4a",
        duration=duration,
        **timeouts,
    )


async def is_allowed(update: Update) -> bool:
    user = update.effective_user
    if user and user.id in ALLOWED_USER_IDS:
        return True
    if user and update.effective_chat.type == ChatType.PRIVATE:
        await update.message.reply_text(
            f"הבוט הזה פרטי. מזהה הטלגרם שלך: {user.id}"
        )
    return False


async def on_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if await is_allowed(update):
        await update.message.reply_text(
            "אפשר לשלוח לי סרטון או קישור לרילס, ולבחור: תמלול, הודעה קולית או נגן."
        )


async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    video, url = find_video(message), find_url(message)
    if not (video or url) and message.chat.type != ChatType.PRIVATE:
        return  # ordinary group chatter
    if not await is_allowed(update):
        return
    if not (video or url):
        await message.reply_text("אפשר לשלוח לי סרטון או קישור לרילס.")
    elif video and is_too_big(video) and not url:
        await message.reply_text(
            "הסרטון גדול מ-20MB, וטלגרם לא מאפשרת לבוטים להוריד קבצים כאלה. "
            "אם יש קישור לסרטון, אפשר לשלוח אותו במקום."
        )
    else:
        # Quoting the message is what lets on_choice find the video again, even
        # after a restart.
        await message.reply_text("מה להכין?", reply_markup=CHOICES, do_quote=True)


async def on_choice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if query.from_user.id not in ALLOWED_USER_IDS:
        await query.answer("הבוט הזה פרטי.")
        return
    await query.answer()

    # The buttons stay on screen for a moment, so a double tap arrives twice.
    active = context.bot_data.setdefault("active", set())
    key = (query.message.chat.id, query.message.message_id)
    if key in active:
        return
    active.add(key)
    try:
        await run_job(query.message, query.data, context.bot_data["model"])
    finally:
        active.discard(key)


async def run_job(status: Message, choice: str, model: WhisperModel) -> None:
    """Do the work behind a button. The message with the buttons shows progress."""
    source = getattr(status, "reply_to_message", None)
    if not source:
        await status.get_bot().send_message(
            status.chat.id, "ההודעה המקורית כבר לא זמינה. צריך לשלוח את הסרטון שוב."
        )
        return
    video, url = find_video(source), find_url(source)
    if video and url and is_too_big(video):
        video = None

    try:
        if choice == TRANSCRIPT and job_lock.locked():
            await status.edit_text("בתור: סרטון אחר בתמלול כרגע.")
        async with job_lock if choice == TRANSCRIPT else contextlib.nullcontext():
            with tempfile.TemporaryDirectory() as tmp:
                workdir = Path(tmp)
                await status.edit_text("מוריד…")
                if video:
                    audio = await download_video(video, workdir)
                    await asyncio.to_thread(check_has_audio, audio.path)
                else:
                    audio = await asyncio.to_thread(download_audio, url, workdir)

                if choice == TRANSCRIPT:
                    await status.edit_text("מתמלל…")
                    text = await asyncio.to_thread(transcribe, model, audio.path)
                    await send_transcript(source, text)
                else:
                    await status.edit_text("מכין את ההקלטה…")
                    output = await asyncio.to_thread(
                        convert, audio.path, workdir, choice
                    )
                    await send_audio(source, choice, audio._replace(path=output))
        await status.delete()
    except UserError as error:
        await status.edit_text(str(error))
    except yt_dlp.utils.YoutubeDLError as error:
        log.warning("Download failed for %s: %s", url, error)
        await status.edit_text(download_error_text(error))
    except Exception:
        log.exception("Job failed (%s, %s)", choice, url or "uploaded video")
        await status.edit_text("משהו השתבש. הפרטים בלוג של הבוט.")


def build_app(token: str, model: WhisperModel) -> Application:
    app = Application.builder().token(token).build()
    app.bot_data["model"] = model
    new_message = filters.UpdateType.MESSAGE
    app.add_handler(CommandHandler("start", on_start, filters=new_message))
    video = filters.VIDEO | filters.VIDEO_NOTE | filters.Document.VIDEO
    content = video | filters.TEXT | filters.CAPTION
    app.add_handler(
        MessageHandler(new_message & content & ~filters.COMMAND, on_message)
    )
    # block=False keeps the bot responsive while a job is running.
    app.add_handler(CallbackQueryHandler(on_choice, block=False))
    return app


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set")
    if not ALLOWED_USER_IDS:
        log.warning("ALLOWED_USER_IDS is empty: nobody can use the bot yet")

    name = os.getenv("WHISPER_MODEL") or DEFAULT_MODEL
    log.info("Loading model %s (the first run downloads it)", name)
    model = WhisperModel(
        name,
        device="cpu",
        compute_type="int8",
        cpu_threads=int(os.getenv("WHISPER_THREADS") or 2),
    )
    log.info("Model ready, polling Telegram")
    build_app(token, model).run_polling(
        allowed_updates=[Update.MESSAGE, Update.CALLBACK_QUERY]
    )


if __name__ == "__main__":
    main()
