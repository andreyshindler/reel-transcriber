"""Telegram bot: send a link to a reel or video, get the transcript back."""

import asyncio
import io
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path

import yt_dlp
from faster_whisper import WhisperModel
from telegram import Message, MessageEntity, Update
from telegram.constants import ChatType
from telegram.ext import (
    Application,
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
LOGIN_HINTS = ("login", "log in", "sign in", "cookies", "rate-limit", "empty media")

job_lock = asyncio.Lock()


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


def download_audio(url: str, workdir: Path) -> Path:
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
        ydl.extract_info(url, download=True)

    audio = workdir / "audio.mp3"
    if not audio.exists():
        raise yt_dlp.utils.DownloadError("No video or audio found at this link")
    return audio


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
    text = f"Couldn't download this link.\n\n{reason[:500]}"
    if any(hint in reason.lower() for hint in LOGIN_HINTS):
        text += "\n\nThe site wants a login. Refresh cookies.txt (see the README)."
    return text


async def send_transcript(message: Message, text: str) -> None:
    if not text:
        await message.reply_text("No speech found in this video.")
    elif len(text) <= MAX_MESSAGE_CHARS:
        await message.reply_text(text)
    else:
        await message.reply_document(
            io.BytesIO(text.encode("utf-8")), filename="transcript.txt"
        )


async def is_allowed(update: Update) -> bool:
    user = update.effective_user
    if user and user.id in ALLOWED_USER_IDS:
        return True
    if user and update.effective_chat.type == ChatType.PRIVATE:
        await update.message.reply_text(
            f"This bot is private. Your Telegram ID is {user.id}."
        )
    return False


async def on_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if await is_allowed(update):
        await update.message.reply_text(
            "Send me a link to a reel or video and I'll reply with the transcript."
        )


async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    url = find_url(message)
    if not url and message.chat.type != ChatType.PRIVATE:
        return  # ordinary group chatter
    if not await is_allowed(update):
        return
    if not url:
        await message.reply_text("Send me a link to a reel or video.")
        return

    status = await message.reply_text(
        "Queued: another video is being processed." if job_lock.locked() else "Starting…"
    )
    try:
        async with job_lock:
            with tempfile.TemporaryDirectory() as tmp:
                await status.edit_text("Downloading…")
                audio = await asyncio.to_thread(download_audio, url, Path(tmp))
                await status.edit_text("Transcribing…")
                text = await asyncio.to_thread(
                    transcribe, context.bot_data["model"], audio
                )
        await send_transcript(message, text)
        await status.delete()
    except yt_dlp.utils.YoutubeDLError as error:
        log.warning("Download failed for %s: %s", url, error)
        await status.edit_text(download_error_text(error))
    except Exception:
        log.exception("Job failed for %s", url)
        await status.edit_text("Something went wrong. Details are in the bot's log.")


def build_app(token: str, model: WhisperModel) -> Application:
    app = Application.builder().token(token).build()
    app.bot_data["model"] = model
    new_message = filters.UpdateType.MESSAGE
    app.add_handler(CommandHandler("start", on_start, filters=new_message))
    # block=False lets a second link get its "Queued" reply while a job is running.
    app.add_handler(
        MessageHandler(
            new_message & (filters.TEXT | filters.CAPTION) & ~filters.COMMAND,
            on_message,
            block=False,
        )
    )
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
    build_app(token, model).run_polling(allowed_updates=[Update.MESSAGE])


if __name__ == "__main__":
    main()
