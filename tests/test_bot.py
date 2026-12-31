"""Runs the real bot application against a fake Telegram server.

Downloads, ffmpeg and message handling are real. Only Telegram and the speech
model are replaced.
"""

import asyncio
import functools
import http.server
import json
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import yt_dlp
from telegram import Update
from telegram.ext import Application
from telegram.request import BaseRequest

sys.path.insert(0, str(Path(__file__).parent.parent))
import bot

ME = {"id": 99, "is_bot": True, "first_name": "Bot", "username": "test_bot"}
OWNER, STRANGER = 1, 2


class FakeTelegram(BaseRequest):
    """Records API calls and serves files as Telegram would."""

    def __init__(self):
        self.calls = []
        self.files = {}

    read_timeout = 5

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    async def do_request(self, url, method, request_data=None, **timeouts):
        if "/file/bot" in url:
            return 200, self.files[url.rsplit("/", 1)[1]]
        name = url.rsplit("/", 1)[1]
        params = dict(request_data.parameters) if request_data else {}
        if request_data and request_data.multipart_data:
            params["upload"] = next(iter(request_data.multipart_data.values()))
        self.calls.append((name, params))
        if name == "getMe":
            result = ME
        elif name == "getFile":
            file_id = params["file_id"]
            result = {"file_id": file_id, "file_unique_id": "u", "file_path": file_id}
        elif name in ("answerCallbackQuery", "deleteMessage"):
            result = True
        else:
            result = {"message_id": 500, "date": 0, "chat": {"id": 1, "type": "private"}}
        return 200, json.dumps({"ok": True, "result": result}).encode()

    def named(self, name):
        return [params for call, params in self.calls if call == name]

    def texts(self):
        return [p["text"] for _, p in self.calls if "text" in p]


class FakeModel:
    text = "שלום world"

    def transcribe(self, path, **kwargs):
        from faster_whisper.audio import decode_audio

        assert len(decode_audio(path)) >= 16000
        segments = (SimpleNamespace(text=f" {word}") for word in self.text.split())
        return segments, SimpleNamespace(duration=1, language="he")


@pytest.fixture(autouse=True)
def settings(monkeypatch, tmp_path):
    monkeypatch.setattr(bot, "ALLOWED_USER_IDS", frozenset({OWNER}))
    monkeypatch.setattr(bot, "COOKIES_FILE", tmp_path / "cookies.txt")
    monkeypatch.setattr(bot, "job_lock", asyncio.Lock())


@pytest.fixture
def telegram(monkeypatch):
    fake = FakeTelegram()
    builder = Application.builder
    monkeypatch.setattr(
        bot.Application,
        "builder",
        lambda: builder().request(fake).get_updates_request(FakeTelegram()),
    )
    return fake


@pytest.fixture(scope="session")
def site(tmp_path_factory):
    """Videos with and without sound, on disk and served over local HTTP."""
    root = tmp_path_factory.mktemp("site")
    picture = ["-f", "lavfi", "-i", "testsrc=duration=1:size=64x64"]
    sound = ["-f", "lavfi", "-i", "sine=duration=1"]
    for name, inputs in {"reel": picture + sound, "silent": picture}.items():
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", *inputs, str(root / f"{name}.mp4")],
            check=True,
        )
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(root)
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(root=root, url=f"http://127.0.0.1:{server.server_port}")
    server.shutdown()


def message(chat_type="private", user=OWNER, **content):
    return {
        "message_id": 10,
        "date": 0,
        "chat": {"id": 1, "type": chat_type},
        "from": {"id": user, "is_bot": False, "first_name": "User"},
        **content,
    }


def video(name="reel.mp4", size=1000):
    return {
        "file_id": name,
        "file_unique_id": "u",
        "width": 64,
        "height": 64,
        "duration": 1,
        "file_size": size,
    }


def tap(choice, source, user=OWNER):
    """The update Telegram sends when a button under the bot's reply is tapped."""
    prompt = {
        "message_id": 11,
        "date": 1,
        "chat": source["chat"] if source else {"id": 1, "type": "private"},
        "from": ME,
        "text": "?",
    }
    if source:
        prompt["reply_to_message"] = source
    return {
        "callback_query": {
            "id": "1",
            "chat_instance": "1",
            "from": {"id": user, "is_bot": False, "first_name": "User"},
            "data": choice,
            "message": prompt,
        }
    }


def run(*updates, model=None, during=None):
    async def go():
        app = bot.build_app("1:test", model or FakeModel())
        async with app:
            await app.start()
            for number, update in enumerate(updates):
                await app.process_update(
                    Update.de_json({"update_id": number, **update}, app.bot)
                )
            if during:
                await during()
            await app.stop()  # waits for running jobs

    asyncio.run(go())


def is_opus_voice(data, tmp_path):
    path = tmp_path / "sent.ogg"
    path.write_bytes(data)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries"]
        + ["format=format_name:stream=codec_name,codec_type", "-of", "json", str(path)],
        capture_output=True,
        check=True,
    )
    info = json.loads(probe.stdout)
    return info["format"]["format_name"] == "ogg" and info["streams"] == [
        {"codec_name": "opus", "codec_type": "audio"}
    ]


# Asking what to make


@pytest.mark.parametrize(
    "content",
    [
        {"text": "https://www.instagram.com/reel/Abc/"},
        {"video": video()},
        {"document": {"file_id": "a", "file_unique_id": "u", "mime_type": "video/mp4"}},
        {"video_note": {**video(), "length": 64}},
        {"video": video(size=50_000_000), "caption": "https://example.com/v"},
    ],
    ids=["link", "video", "video file", "round video", "big video with link"],
)
def test_offers_all_choices(telegram, content):
    run({"message": message(**content)})
    (sent,) = telegram.named("sendMessage")
    buttons = [b for row in sent["reply_markup"]["inline_keyboard"] for b in row]
    choices = [bot.TRANSCRIPT, bot.VOICE, bot.TRACK]
    assert [b["callback_data"] for b in buttons] == choices
    assert sent["reply_parameters"]["message_id"] == 10


def test_big_video_is_refused(telegram):
    run({"message": message(video=video(size=50_000_000))})
    (sent,) = telegram.named("sendMessage")
    assert "20MB" in sent["text"] and "reply_markup" not in sent


def test_stranger_is_refused(telegram, site):
    source = message(user=STRANGER, video=video())
    run({"message": source}, tap(bot.VOICE, source, user=STRANGER))
    (sent,) = telegram.named("sendMessage")
    assert str(STRANGER) in sent["text"] and "reply_markup" not in sent
    assert not telegram.named("getFile")


def document(name=None, mime_type=None):
    return {
        "document": {
            "file_id": "file",
            "file_unique_id": "u",
            "file_name": name,
            "mime_type": mime_type,
        }
    }


@pytest.mark.parametrize("content", [{"text": "hello"}, document("a.pdf")])
def test_group_chatter_is_ignored(telegram, content):
    run({"message": message(chat_type="supergroup", **content)})
    assert not telegram.texts()


def test_other_files_get_an_explanation(telegram):
    run({"message": message(**document("a.pdf", "application/pdf"))})
    (text,) = telegram.texts()
    assert "אפשר לשלוח לי" in text


RECORDING = {"file_id": "file", "file_unique_id": "u", "duration": 1}


@pytest.mark.parametrize(
    "content, codec",
    [
        ({"voice": RECORDING}, ["-c:a", "libopus", "-f", "ogg"]),
        ({"audio": RECORDING}, ["-c:a", "libmp3lame", "-f", "mp3"]),
        (document("PTT-1.opus"), ["-c:a", "libopus", "-f", "ogg"]),
        (document("a.OGG", "video/ogg"), ["-c:a", "libopus", "-f", "ogg"]),
        (document("a.m4a", "application/octet-stream"), ["-c:a", "aac", "-f", "ipod"]),
        (document("a.aac"), ["-c:a", "aac", "-f", "adts"]),
        (document(None, "audio/wav"), ["-f", "wav"]),
    ],
    ids=["voice", "audio", "opus", "ogg", "m4a", "aac", "no name"],
)
def test_recording_is_transcribed_right_away(telegram, site, tmp_path, content, codec):
    path = tmp_path / "recording"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(site.root / "reel.mp4")]
        + ["-vn", *codec, str(path)],
        check=True,
    )
    telegram.files["file"] = path.read_bytes()
    run({"message": message(**content)})
    sent = telegram.named("sendMessage")
    assert all("reply_markup" not in params for params in sent)
    assert sent[-1]["text"] == FakeModel.text
    assert sent[-1]["reply_parameters"]["message_id"] == 10
    assert telegram.named("deleteMessage")


def test_broken_recording_is_reported(telegram):
    telegram.files["file"] = b"not audio"
    run({"message": message(**document("a.opus"))})
    assert "לא הצלחתי לקרוא" in telegram.texts()[-1]


# Doing the job


@pytest.fixture(params=["link", "video"])
def source(request, telegram, site):
    telegram.files["reel.mp4"] = (site.root / "reel.mp4").read_bytes()
    if request.param == "link":
        return message(text=f"{site.url}/reel.mp4")
    return message(video=video())


def test_transcript(telegram, source):
    run(tap(bot.TRANSCRIPT, source))
    assert telegram.named("sendMessage")[-1]["text"] == FakeModel.text
    assert not telegram.named("sendVoice")
    assert telegram.named("deleteMessage")


def test_voice(telegram, source, tmp_path):
    run(tap(bot.VOICE, source))
    (sent,) = telegram.named("sendVoice")
    assert is_opus_voice(sent["upload"][1], tmp_path)
    assert int(sent["duration"]) == 1
    assert not telegram.named("sendMessage")
    assert telegram.named("deleteMessage")


def test_track(telegram, source, tmp_path):
    run(tap(bot.TRACK, source))
    (sent,) = telegram.named("sendAudio")
    filename, data, mime_type = sent["upload"]
    linked = "text" in source
    assert sent["title"] == ("reel" if linked else "הקלטה")
    assert filename == f"{sent['title']}.m4a"
    assert int(sent["duration"]) == 1
    path = tmp_path / "sent.m4a"
    path.write_bytes(data)
    assert bot.get_duration(path) == pytest.approx(1, abs=0.1)
    assert data.index(b"moov") < data.index(b"mdat")  # can seek while streaming
    assert telegram.named("deleteMessage")


def test_track_is_named_after_an_uploaded_file(telegram, site):
    telegram.files["reel.mp4"] = (site.root / "reel.mp4").read_bytes()
    named = {**video(), "file_name": "הרצאה.mp4"}
    run(tap(bot.TRACK, message(video=named)))
    assert telegram.named("sendAudio")[0]["title"] == "הרצאה"


@pytest.fixture(scope="session")
def long_audio(tmp_path_factory):
    path = tmp_path_factory.mktemp("long") / "audio.mp3"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi"]
        + ["-i", "anoisesrc=duration=60:amplitude=0.3", str(path)],
        check=True,
    )
    return path


@pytest.mark.parametrize("choice", [bot.VOICE, bot.TRACK])
@pytest.mark.parametrize("limit", [400_000, 210_000])
def test_long_recording_is_squeezed_under_the_limit(
    monkeypatch, tmp_path, long_audio, limit, choice
):
    # At the normal bitrates, a minute takes about 480 KB or more.
    monkeypatch.setattr(bot, "MAX_UPLOAD_BYTES", limit)
    size = bot.convert(long_audio, tmp_path, choice).stat().st_size
    assert limit * 0.7 < size <= limit


@pytest.mark.parametrize("choice", [bot.VOICE, bot.TRACK])
def test_hopelessly_long_recording_is_refused(
    monkeypatch, tmp_path, long_audio, choice
):
    monkeypatch.setattr(bot, "MAX_UPLOAD_BYTES", 100_000)
    with pytest.raises(bot.UserError):
        bot.convert(long_audio, tmp_path, choice)


def test_double_tap_runs_once(telegram, source):
    run(tap(bot.VOICE, source), tap(bot.VOICE, source))
    assert len(telegram.named("sendVoice")) == 1


@pytest.mark.parametrize("choice", [bot.TRANSCRIPT, bot.VOICE, bot.TRACK])
def test_silent_video(telegram, site, choice):
    telegram.files["silent.mp4"] = (site.root / "silent.mp4").read_bytes()
    run(tap(choice, message(video=video("silent.mp4"))))
    assert "אין קול" in telegram.texts()[-1]


def test_failed_download_is_reported(telegram, site):
    run(tap(bot.VOICE, message(text=f"{site.url}/missing.mp4")))
    assert "לא הצלחתי להוריד" in telegram.texts()[-1]


def test_deleted_original_is_reported(telegram):
    run(tap(bot.VOICE, None))
    assert "לשלוח את הסרטון שוב" in telegram.texts()[-1]


def test_voice_does_not_wait_for_a_transcription(telegram, source):
    async def during():
        for _ in range(100):
            if telegram.named("sendVoice"):
                break
            await asyncio.sleep(0.1)
        assert telegram.named("sendVoice")
        assert any("בתור" in text for text in telegram.texts())
        assert not telegram.named("sendMessage")
        bot.job_lock.release()

    asyncio.run(bot.job_lock.acquire())
    other = {**tap(bot.VOICE, source)}
    other["callback_query"]["message"]["message_id"] = 12
    run(tap(bot.TRANSCRIPT, source), other, during=during)
    assert telegram.named("sendMessage")[-1]["text"] == FakeModel.text


def test_long_transcript_is_sent_as_file(telegram, source):
    model = FakeModel()
    model.text = " ".join(["מילה"] * 1000)
    run(tap(bot.TRANSCRIPT, source), model=model)
    (sent,) = telegram.named("sendDocument")
    assert sent["upload"][0] == "transcript.txt"
    assert sent["upload"][1].decode() == model.text


# Helpers


def test_parse_user_ids():
    assert bot.parse_user_ids("1, 2 3,") == {1, 2, 3}
    assert bot.parse_user_ids("") == frozenset()


def test_find_url():
    def find(text, **extra):
        return bot.find_url(Update.de_json(
            {"update_id": 1, "message": message(text=text, **extra)}, None
        ).message)

    url = "https://www.instagram.com/reel/Abc/?igsh=x"
    assert find(f"look ({url}).") == url
    assert find("no link") is None
    hidden = {"type": "text_link", "offset": 0, "length": 4, "url": url}
    assert find("here", entities=[hidden]) == url


@pytest.mark.parametrize("cookies", [None, "", "# Netscape HTTP Cookie File\n"])
def test_cookies_file_is_left_alone(site, tmp_path, cookies):
    if cookies is not None:
        bot.COOKIES_FILE.write_text(cookies)
        bot.COOKIES_FILE.chmod(0o444)
    workdir = tmp_path / "work"
    workdir.mkdir()
    audio = bot.download_audio(f"{site.url}/reel.mp4", workdir)
    assert (audio.path.suffix, audio.title) == (".mp3", "reel")
    if cookies is not None:
        assert bot.COOKIES_FILE.read_text() == cookies


@pytest.mark.parametrize(
    "title, clean",
    [
        ("22K views · 464 reactions | Макс теряем контроль", "Макс теряем контроль"),
        ("1.2M views · 3 comments | שלום | עולם", "שלום | עולם"),
        ("5 views of Rome", "5 views of Rome"),
    ],
)
def test_title_loses_its_counters(title, clean):
    assert bot.COUNTERS_RE.sub("", title) == clean


def test_login_error_mentions_cookies():
    error = yt_dlp.utils.DownloadError("ERROR: [Instagram] login required")
    assert "cookies.txt" in bot.download_error_text(error)
