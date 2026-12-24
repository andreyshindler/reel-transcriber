import asyncio
import functools
import http.server
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yt_dlp
from telegram import MessageEntity

sys.path.insert(0, str(Path(__file__).parent.parent))
import bot


def make_message(text="", entities=(), chat_type="private"):
    status = SimpleNamespace(edit_text=AsyncMock(), delete=AsyncMock())
    return SimpleNamespace(
        text=text,
        caption=None,
        entities=entities,
        caption_entities=(),
        chat=SimpleNamespace(type=chat_type),
        reply_text=AsyncMock(return_value=status),
        reply_document=AsyncMock(),
        status=status,
    )


def make_update(message, user_id=1):
    return SimpleNamespace(
        message=message,
        effective_user=SimpleNamespace(id=user_id),
        effective_chat=message.chat,
    )


class FakeModel:
    def transcribe(self, path, **kwargs):
        assert Path(path).stat().st_size
        segments = (SimpleNamespace(text=t) for t in (" שלום", " world"))
        return segments, SimpleNamespace(duration=1, language="he")


CONTEXT = SimpleNamespace(bot_data={"model": FakeModel()})


@pytest.fixture(autouse=True)
def settings(monkeypatch, tmp_path):
    monkeypatch.setattr(bot, "ALLOWED_USER_IDS", frozenset({1}))
    monkeypatch.setattr(bot, "COOKIES_FILE", tmp_path / "cookies.txt")
    monkeypatch.setattr(bot, "job_lock", asyncio.Lock())


@pytest.fixture(scope="session")
def video_url(tmp_path_factory):
    """A real video with sound, served over local HTTP."""
    root = tmp_path_factory.mktemp("site")
    subprocess.run(
        ["ffmpeg", "-loglevel", "error"]
        + ["-f", "lavfi", "-i", "testsrc=duration=1:size=64x64"]
        + ["-f", "lavfi", "-i", "sine=duration=1", str(root / "reel.mp4")],
        check=True,
    )
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(root)
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/reel.mp4"
    server.shutdown()


def test_parse_user_ids():
    assert bot.parse_user_ids("1, 2 3,") == {1, 2, 3}
    assert bot.parse_user_ids("") == frozenset()


def test_find_url():
    url = "https://www.instagram.com/reel/Abc/?igsh=x"
    assert bot.find_url(make_message(f"look ({url}).")) == url
    assert bot.find_url(make_message("no link")) is None
    hidden = MessageEntity(MessageEntity.TEXT_LINK, 0, 4, url=url)
    assert bot.find_url(make_message("here", [hidden])) == url


@pytest.mark.parametrize("cookies", [None, "", "# Netscape HTTP Cookie File\n"])
def test_download_audio(video_url, tmp_path, cookies):
    if cookies is not None:
        bot.COOKIES_FILE.write_text(cookies)
        bot.COOKIES_FILE.chmod(0o444)
    workdir = tmp_path / "work"
    workdir.mkdir()
    audio = bot.download_audio(video_url, workdir)
    assert audio.suffix == ".mp3"
    if cookies is not None:
        assert bot.COOKIES_FILE.read_text() == cookies


def test_audio_decodes_with_installed_pyav(video_url, tmp_path):
    from faster_whisper.audio import decode_audio

    samples = decode_audio(str(bot.download_audio(video_url, tmp_path)))
    assert len(samples) >= 16000


def test_link_gets_transcript(video_url):
    message = make_message(video_url)
    asyncio.run(bot.on_message(make_update(message), CONTEXT))
    message.reply_text.assert_awaited_with("שלום world")
    message.status.delete.assert_awaited_once()


def test_failed_download_is_reported(video_url):
    message = make_message(video_url + ".missing")
    asyncio.run(bot.on_message(make_update(message), CONTEXT))
    assert "Couldn't download" in message.status.edit_text.await_args.args[0]
    assert not bot.job_lock.locked()


def test_login_error_mentions_cookies():
    error = yt_dlp.utils.DownloadError("ERROR: [Instagram] login required")
    assert "cookies.txt" in bot.download_error_text(error)


def test_stranger_is_refused(video_url):
    message = make_message(video_url)
    asyncio.run(bot.on_message(make_update(message, user_id=2), CONTEXT))
    message.reply_text.assert_awaited_once()
    assert "private" in message.reply_text.await_args.args[0]


def test_group_chatter_is_ignored():
    message = make_message("hello", chat_type="supergroup")
    asyncio.run(bot.on_message(make_update(message), CONTEXT))
    message.reply_text.assert_not_awaited()


def test_second_link_is_queued(video_url):
    async def run():
        message = make_message(video_url)
        await bot.job_lock.acquire()
        job = asyncio.create_task(bot.on_message(make_update(message), CONTEXT))
        await asyncio.sleep(0.05)
        assert "Queued" in message.reply_text.await_args.args[0]
        message.status.edit_text.assert_not_awaited()
        bot.job_lock.release()
        await job
        message.reply_text.assert_awaited_with("שלום world")

    asyncio.run(run())


def test_long_transcript_is_sent_as_file():
    message = make_message()
    text = "א" * (bot.MAX_MESSAGE_CHARS + 1)
    asyncio.run(bot.send_transcript(message, text))
    message.reply_text.assert_not_awaited()
    call = message.reply_document.await_args
    assert call.args[0].read().decode() == text
    assert call.kwargs["filename"] == "transcript.txt"
