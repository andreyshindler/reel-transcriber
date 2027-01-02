"""Runs the real bot application against a fake Telegram server.

Downloads, ffmpeg and message handling are real. Only Telegram and the speech
model are replaced.
"""

import asyncio
import functools
import http.server
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yt_dlp
from telegram import Update
from telegram.error import BadRequest, NetworkError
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
        self.failures = {}  # how many times each method should lose its connection
        self.floods = {}  # how many times each method should be told to wait

    read_timeout = 5

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    async def do_request(self, url, method, request_data=None, **timeouts):
        if "/file/bot" in url:
            return 200, self.files[url.rsplit("/", 1)[1]]
        name = url.rsplit("/", 1)[1]
        if self.failures.get(name):
            self.failures[name] -= 1
            raise NetworkError("Bad Gateway")
        if self.floods.get(name):
            self.floods[name] -= 1
            error = {"ok": False, "description": "Too Many Requests: retry after 1"}
            return 429, json.dumps({**error, "parameters": {"retry_after": 1}}).encode()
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
            result = {
                "message_id": 500,
                "date": 0,
                "chat": {"id": 1, "type": "private"},
            }
        return 200, json.dumps({"ok": True, "result": result}).encode()

    def named(self, name):
        return [params for call, params in self.calls if call == name]

    def texts(self):
        return [p["text"] for _, p in self.calls if "text" in p]


class FakeModel:
    text = "שלום world"

    def __init__(self):
        self.model = SimpleNamespace(
            model_is_loaded=True, load_model=self.load, unload_model=self.unload
        )

    def load(self):
        self.model.model_is_loaded = True

    def unload(self):
        self.model.model_is_loaded = False

    def transcribe(self, samples, **kwargs):
        assert self.model.model_is_loaded
        assert len(samples) >= 14000
        segments = (
            SimpleNamespace(text=f" {word}", start=0, end=0.5)
            for word in self.text.split()
        )
        return segments, SimpleNamespace(language="he")


class GeneralModel(FakeModel):
    """Hears two sentences, with a pause between them."""

    language = "en"
    text = "Hello my good friends. This is {\\b0}a test"

    def detect_language(self, samples, vad_filter):
        return self.language, 1, []

    def transcribe(self, samples, *, word_timestamps, language, hotwords, **kwargs):
        assert language == self.language and bool(hotwords) == (language == "en")
        words = [
            SimpleNamespace(word=f" {word}", start=n * 0.1, end=n * 0.1 + 0.1)
            for n, word in enumerate(self.text.split())
        ]
        segment = SimpleNamespace(
            text=f" {self.text}",
            start=0,
            end=len(words) * 0.1,
            words=words if word_timestamps else None,
        )
        return iter([segment]), SimpleNamespace(language=self.language)


@pytest.fixture(autouse=True)
def settings(monkeypatch, tmp_path):
    monkeypatch.setattr(bot, "ALLOWED_USER_IDS", frozenset({OWNER}))
    monkeypatch.setattr(bot, "COOKIES_FILE", tmp_path / "cookies.txt")
    monkeypatch.setattr(bot, "job_lock", asyncio.Lock())
    monkeypatch.setattr(bot, "PROGRESS_INTERVAL", 0.02)
    monkeypatch.setattr(bot, "BUSY_FILE", tmp_path / "busy")
    monkeypatch.setattr(bot, "load_general_model", lambda job: GeneralModel())
    # Tests must never reach a real Claude account.
    for name in list(os.environ):
        if name.startswith(("ANTHROPIC_", "CLAUDE")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))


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


def run(*updates, model=None, during=None, on_app=None):
    async def go():
        app = bot.build_app("1:test", bot.IdleModel(model or FakeModel(), 60))
        if on_app:
            on_app(app)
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
    assert "מה להכין" not in str(sent)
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
    if "text" in source:
        title, author = sent["caption"].split("\n")
        assert title == "reel"
        assert author.startswith("127.0.0.1:")
    else:  # a video without a name
        assert "caption" not in sent
    assert not telegram.named("sendMessage")
    assert telegram.named("deleteMessage")


def test_track(telegram, source, tmp_path):
    run(tap(bot.TRACK, source))
    (sent,) = telegram.named("sendAudio")
    filename, data, mime_type = sent["upload"]
    linked = "text" in source
    assert sent["title"] == ("reel" if linked else "הקלטה")
    # The site's address, because this one does not say who made the video.
    assert sent["performer"].startswith("127.0.0.1:" if linked else "Telegram")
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


def test_voice_caption_fits_telegram(telegram, tmp_path, long_audio):
    audio = bot.Audio(long_audio, "א" * 5000, "Someone")
    sent = []

    async def reply_voice(path, **options):
        sent.append(options["caption"])

    asyncio.run(
        bot.send_audio(SimpleNamespace(reply_voice=reply_voice), bot.VOICE, audio)
    )
    assert sent == ["א" * 300 + "\nSomeone"]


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
    size = bot.convert(long_audio, tmp_path, choice, bot.Job()).stat().st_size
    assert limit * 0.7 < size <= limit


@pytest.mark.parametrize(
    "choice, minutes, bitrate",
    [
        (bot.VOICE, 1, 64_000),
        (bot.VOICE, 3, 40_000),
        (bot.VOICE, 4, 30_000),
        (bot.VOICE, 5, 64_000),  # too long for a sound wave, so keep the quality
        (bot.TRACK, 3, 96_000),
    ],
)
def test_short_voice_is_small_enough_for_a_sound_wave(choice, minutes, bitrate):
    assert bot.pick_bitrate(bot.FORMATS[choice], minutes * 60) == bitrate


@pytest.mark.parametrize("choice", [bot.VOICE, bot.TRACK])
def test_hopelessly_long_recording_is_refused(
    monkeypatch, tmp_path, long_audio, choice
):
    monkeypatch.setattr(bot, "MAX_UPLOAD_BYTES", 100_000)
    with pytest.raises(bot.UserError):
        bot.convert(long_audio, tmp_path, choice, bot.Job())


def test_double_tap_runs_once(telegram, source):
    run(tap(bot.VOICE, source), tap(bot.VOICE, source))
    assert len(telegram.named("sendVoice")) == 1


@pytest.mark.parametrize("choice", [bot.TRANSCRIPT, bot.VOICE, bot.TRACK])
def test_silent_video(telegram, site, choice):
    telegram.files["silent.mp4"] = (site.root / "silent.mp4").read_bytes()
    run(tap(choice, message(video=video("silent.mp4"))))
    assert "אין קול" in telegram.texts()[-1]


def test_silent_link(telegram, site):
    run(tap(bot.VOICE, message(text=f"{site.url}/silent.mp4")))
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


# Long jobs


def tap_status(choice, message_id=11, **content):
    """A tap on a button under one of the bot's own messages."""
    update = tap(choice, None)
    update["callback_query"]["message"].update(message_id=message_id, **content)
    return update


async def wait_for(condition):
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("timed out")


class SlowModel(FakeModel):
    """Talks until it is stopped."""

    def transcribe(self, samples, **kwargs):
        def segments():
            for _ in range(500):
                time.sleep(0.01)
                yield SimpleNamespace(text=" word", start=0, end=0.5)
            raise AssertionError("was not cancelled")

        return segments(), SimpleNamespace(language="he")


def jobs_in(caplog):
    lines = [text for text in caplog.messages if text.startswith("Job ")]
    return [re.sub(r"Job \d+ |, \d+s$", "", text) for text in lines]


def test_jobs_are_logged(telegram, site, caplog):
    caplog.set_level("INFO")
    telegram.files["silent.mp4"] = (site.root / "silent.mp4").read_bytes()
    run(tap(bot.VOICE, message(text=f"{site.url}/reel.mp4?secret=1")))
    run(tap(bot.TRANSCRIPT, message(video=video("silent.mp4"))))
    link, done, upload, failed = jobs_in(caplog)
    assert (link, done) == ("started: voice of a link to 127.0.0.1", "done")
    assert upload.startswith("started: transcript of video, ")
    assert failed == "failed: אין קול בקובץ הזה."


def test_connection_problems_take_one_line(telegram, caplog):
    async def during():
        await app.process_error(None, NetworkError("Bad Gateway"))
        await app.process_error(None, BadRequest("Message is too long"))

    app = None

    def keep(built):
        nonlocal app
        app = built

    run(during=during, on_app=keep)
    network, other = [r for r in caplog.records if r.levelname in ("WARNING", "ERROR")]
    assert "Bad Gateway" in network.message and not network.exc_info
    assert other.exc_info


def test_log_file(monkeypatch, tmp_path):
    monkeypatch.setattr(bot, "LOG_FILE", tmp_path / "missing" / "bot.log")
    bot.log_to_file()  # without the mount, for example outside Docker
    monkeypatch.setattr(bot, "LOG_FILE", tmp_path / "bot.log")
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [logging.StreamHandler()])
    bot.log_to_file()
    bot.log.warning("שלום")
    root.handlers[-1].close()
    assert "שלום" in bot.LOG_FILE.read_text("utf-8")


def test_model_is_in_memory_only_around_transcriptions(site):
    whisper = FakeModel()
    model = bot.IdleModel(whisper, 0.3)
    assert not whisper.model.model_is_loaded
    for _ in range(2):
        for _ in range(3):  # not unloaded between transcriptions that follow closely
            assert model.transcribe(site.root / "reel.mp4", bot.Job())
            time.sleep(0.1)
            assert whisper.model.model_is_loaded
        time.sleep(0.5)
        assert not whisper.model.model_is_loaded


def test_cancel_a_running_transcription(telegram, source, caplog):
    caplog.set_level("INFO")

    async def during():
        await wait_for(lambda: any("מתמלל… " in text for text in telegram.texts()))
        assert bot.BUSY_FILE.exists()
        await app.process_update(
            Update.de_json({"update_id": 9, **tap_status(bot.CANCEL)}, app.bot)
        )

    app = None

    def keep(built):
        nonlocal app
        app = built

    run(tap(bot.TRANSCRIPT, source), model=SlowModel(), during=during, on_app=keep)
    last = telegram.named("editMessageText")[-1]
    assert last["text"] == "בוטל." and "reply_markup" not in last
    assert jobs_in(caplog)[-1] == "cancelled"
    assert "ביטול" in str(telegram.named("editMessageText")[0]["reply_markup"])
    assert not telegram.named("sendMessage")
    assert not bot.BUSY_FILE.exists()
    assert not bot.job_lock.locked()


def test_cancel_while_queued(telegram, source):
    async def during():
        await wait_for(lambda: any("בתור" in text for text in telegram.texts()))
        await app.process_update(
            Update.de_json({"update_id": 9, **tap_status(bot.CANCEL)}, app.bot)
        )
        await wait_for(lambda: telegram.texts()[-1] == "בוטל.")
        assert bot.job_lock.locked()  # the job in front is not affected

    app = None

    def keep(built):
        nonlocal app
        app = built

    asyncio.run(bot.job_lock.acquire())
    run(tap(bot.TRANSCRIPT, source), during=during, on_app=keep)


def test_cancel_after_a_restart(telegram):
    run(tap_status(bot.CANCEL))
    assert "צריך לשלוח שוב" in telegram.texts()[-1]


class RecordingJob(bot.Job):
    """Remembers every text that it showed."""

    def __init__(self):
        self.shown = []
        super().__init__()

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name == "text":
            self.shown.append(value)


def test_conversion_shows_its_progress(monkeypatch, long_audio, tmp_path):
    # Read the file at 20 times the speed of playback, to have time to watch.
    real_popen = subprocess.Popen

    def popen(command, **options):
        if "-progress" in command:
            command = [command[0], "-readrate", "20", *command[1:]]
        return real_popen(command, **options)

    monkeypatch.setattr(bot.subprocess, "Popen", popen)
    job = RecordingJob()
    bot.convert(long_audio, tmp_path, bot.VOICE, job)
    percents = [int(re.search(r"(\d+)%", text)[1]) for text in job.shown if "%" in text]
    assert len(set(percents)) >= 3
    assert percents == sorted(percents)
    assert 0 < percents[0] < 50 < percents[-1] <= 100


def test_cancel_stops_ffmpeg(long_audio, tmp_path):
    job = bot.Job()
    job.cancel()
    with pytest.raises(bot.UserError):
        bot.convert(long_audio, tmp_path, bot.VOICE, job)


def test_transcript_survives_a_lost_connection(monkeypatch, telegram, source):
    async def no_wait(seconds):
        await real_sleep(0)

    real_sleep = asyncio.sleep
    monkeypatch.setattr(bot.asyncio, "sleep", no_wait)
    telegram.failures = {"sendMessage": 2}
    run(tap(bot.TRANSCRIPT, source))
    assert [p["text"] for p in telegram.named("sendMessage")] == [FakeModel.text]


def test_progress_failure_does_not_stop_the_job(telegram, source):
    telegram.failures = {"editMessageText": 1}
    run(tap(bot.TRANSCRIPT, source))
    assert telegram.named("sendMessage")[-1]["text"] == FakeModel.text


@pytest.mark.parametrize("method", ["sendVoice", "deleteMessage"])
def test_waits_when_telegram_asks_to(telegram, source, method):
    telegram.floods = {method: 1}
    run(tap(bot.VOICE, source))
    assert len(telegram.named("sendVoice")) == 1
    assert len(telegram.named("deleteMessage")) == 1


def test_chunks_cover_everything_and_cut_in_silence(monkeypatch, tmp_path):
    # 100 seconds of sound with a pause at 50-52, in chunks of at most a minute.
    path = tmp_path / "audio.wav"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi"]
        + [
            "-i",
            "aevalsrc=if(between(t\\,50\\,52)\\,0\\,sin(2000*t)):d=100",
            str(path),
        ],
        check=True,
    )
    monkeypatch.setattr(bot, "CHUNK_SECONDS", 60)
    lengths = [len(chunk) / bot.SAMPLE_RATE for chunk in bot.read_chunks(path)]
    assert sum(lengths) == pytest.approx(100, abs=0.01)
    assert len(lengths) == 2 and 50 < lengths[0] < 52


def test_progress_text():
    half = "מתמלל… 50%\n\u200e██████░░░░░░"
    assert bot.progress_text(0.5, 600) == half + "\nנשארו בערך 10 דקות"
    assert bot.progress_text(0.5, 60) == half
    assert bot.progress_text(0, 60) == "מתמלל… 0%\n\u200e" + "░" * 12
    assert bot.progress_text(1, 60) == "מתמלל… 99%\n\u200e" + "█" * 12
    assert bot.progress_bar("מוריד…", 1.2) == "מוריד… 100%\n\u200e" + "█" * 12


# Summaries


@pytest.fixture
def claude(monkeypatch):
    """A local stand-in for the Claude API. The real Claude Code talks to it."""
    state = SimpleNamespace(requests=[], status=200, stop_reason="end_turn")
    state.answer = lambda text: "סיכום קצר"
    state.delay = 0

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["content-length"]))
            state.requests.append((self.path, dict(self.headers), json.loads(body)))
            if state.status != 200:
                error = {"type": state.error, "message": "no"}
                reply = json.dumps({"type": "error", "error": error}).encode()
                self.send_response(state.status)
                self.send_header("content-type", "application/json")
                self.send_header("x-should-retry", "false")
            else:
                reply = b"".join(
                    b"event: %s\ndata: %s\n\n"
                    % (event["type"].encode(), json.dumps(event).encode())
                    for event in self.events()
                )
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(reply)))
            self.end_headers()
            try:
                for line in reply.splitlines(keepends=True):
                    if b"text_delta" in line:
                        time.sleep(state.delay)
                    self.wfile.write(line)
            except ConnectionError:
                state.disconnected = True

        def events(self):
            messages = state.requests[-1][2]["messages"]
            said = next(m["content"] for m in messages if m["role"] == "user")
            said = said if isinstance(said, str) else said[-1]["text"]
            usage = {"input_tokens": 5, "output_tokens": 5}
            start = {"id": "m", "type": "message", "role": "assistant", "content": []}
            start |= {"model": "m", "stop_reason": None, "usage": usage}
            yield {"type": "message_start", "message": start}
            block = {"type": "text", "text": ""}
            yield {"type": "content_block_start", "index": 0, "content_block": block}
            for line in state.answer(said).splitlines(keepends=True):
                delta = {"type": "text_delta", "text": line}
                yield {"type": "content_block_delta", "index": 0, "delta": delta}
            yield {"type": "content_block_stop", "index": 0}
            delta = {"stop_reason": state.stop_reason, "stop_sequence": None}
            yield {"type": "message_delta", "delta": delta, "usage": usage}
            yield {"type": "message_stop"}

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "test-token")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield state
    server.shutdown()


@pytest.mark.parametrize("words, offered", [(1000, True), (10, False)])
def test_summary_is_offered_for_long_transcripts(
    telegram, source, claude, words, offered
):
    model = FakeModel()
    model.text = " ".join(["אב"] * words)
    run(tap(bot.TRANSCRIPT, source), model=model)
    assert ("סיכום" in str(telegram.named("sendMessage")[-1])) == offered


def test_summary_is_not_offered_without_a_token(telegram, source):
    model = FakeModel()
    model.text = " ".join(["אב"] * 1000)
    run(tap(bot.TRANSCRIPT, source), model=model)
    assert "reply_markup" not in telegram.named("sendMessage")[-1]


@pytest.mark.parametrize("model", [None, "claude-haiku-5-5"])
def test_summary_of_a_message(monkeypatch, telegram, claude, tmp_path, model):
    secret = tmp_path / "secret.txt"
    secret.write_text("SECRET")
    transcript = f"תמלול @{secret} ארוך"
    monkeypatch.setenv("SUMMARY_MODEL", model or "")
    run(tap_status(bot.SUMMARY, text=transcript))
    assert telegram.named("sendMessage")[-1]["text"] == "סיכום קצר"
    ((_, headers, body),) = claude.requests
    assert headers["Authorization"] == "Bearer test-token"
    assert transcript in json.dumps(body["messages"], ensure_ascii=False)
    assert "SECRET" not in str(body)
    assert not body["tools"]
    assert model in (None, body["model"])


def test_summary_of_a_file(telegram, claude):
    telegram.files["file"] = "תמלול מקובץ".encode()
    content = document("transcript.txt", "text/plain")
    run(tap_status(bot.SUMMARY, text=None, **content))
    assert "תמלול מקובץ" in str(claude.requests[0][2]["messages"])
    assert telegram.named("sendMessage")[-1]["text"] == "סיכום קצר"


@pytest.mark.parametrize(
    "status, error, text",
    [
        (401, "authentication_error", "לא תקין"),
        (404, "not_found_error", "SUMMARY_MODEL"),
        (429, "rate_limit_error", "מגבלת שימוש"),
        (400, "invalid_request_error", "החזיר שגיאה"),
    ],
)
def test_summary_errors_are_explained(telegram, claude, status, error, text):
    claude.status, claude.error = status, error
    run(tap_status(bot.SUMMARY, text="תמלול"))
    assert text in telegram.texts()[-1]


def test_refused_summary_is_explained(telegram, claude):
    claude.stop_reason = "refusal"
    run(tap_status(bot.SUMMARY, text="תמלול"))
    assert "לא הסכים" in telegram.texts()[-1]


# Translations


def translate_lines(text):
    """Translate numbered subtitles as Claude is asked to."""
    return re.sub(r"^(\d+)\. .*$", r"\1. שורה \1", text, flags=re.M)


@pytest.fixture
def drawn(monkeypatch):
    """The subtitles that were given to ffmpeg."""
    texts = []
    real = bot.ass_file

    def ass_file(*args):
        texts.append(real(*args))
        return texts[-1]

    monkeypatch.setattr(bot, "ass_file", ass_file)
    return texts


def test_translation_is_offered_only_with_a_token(telegram, claude, monkeypatch):
    link = {"message": message(text="https://example.com/v")}
    run(link, tap(bot.TRANSLATE, None), tap(bot.BACK, None))
    offer, menu, back = (p for _, p in telegram.calls if "reply_markup" in p)
    assert f'"{bot.TRANSLATE}"' in json.dumps(offer)
    assert bot.SUBTITLES in str(menu) and bot.HEBREW_TEXT in str(menu)
    assert back["reply_markup"] == offer["reply_markup"]
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN")
    run(tap(bot.SUBTITLES, message(text="https://example.com/v")))
    assert "לא מוגדר" in telegram.texts()[-1]


def spoken_words(script):
    """The lines that are shown, with the marked word in brackets."""
    lines = re.findall(r"^Dialogue: (.*?),(.*?),Default,\u200f(.*)$", script, re.M)
    return [
        (start, end, re.sub(r"\{\\1c&H33D6FF&\}(.*?)\{\\r\}", r"[\1]", text))
        for start, end, text in lines
    ]


def test_subtitles(telegram, source, claude, drawn, tmp_path):
    claude.answer = translate_lines
    run(tap(bot.SUBTITLES, source))
    (sent,) = telegram.named("sendVideo")
    path = tmp_path / "sent.mp4"
    path.write_bytes(sent["upload"][1])
    bot.check_has_audio(path)
    assert bot.get_picture_size(path) == (64, 64)
    assert bot.get_duration(path) == pytest.approx(1, abs=0.1)
    assert (int(sent["width"]), int(sent["height"])) == (64, 64)
    assert sent["caption"].endswith("מתורגם מאנגלית")
    ((_, _, body),) = claude.requests
    asked = "1. Hello my good friends.\\n2. This is"
    assert asked in json.dumps(body["messages"], ensure_ascii=False)
    (script,) = drawn
    assert spoken_words(script) == [
        ("0:00:00.00", "0:00:00.29", "[שורה] 1"),
        ("0:00:00.29", "0:00:00.40", "שורה [1]"),
        ("0:00:00.40", "0:00:00.69", "[שורה] 2"),
        ("0:00:00.69", "0:00:01.50", "שורה [2]"),
    ]
    assert telegram.named("deleteMessage")


def test_hebrew_video_is_not_translated(telegram, source, claude, drawn, monkeypatch):
    monkeypatch.setattr(GeneralModel, "language", "he")
    run(tap(bot.SUBTITLES, source))
    (sent,) = telegram.named("sendVideo")
    assert "מתורגם" not in str(sent.get("caption"))
    # Nothing that is said can work as a command to libass.
    spoken = spoken_words(drawn[0])
    assert ("0:00:00.60", "0:00:00.70", "This is [(/b0)a] test") in spoken
    run(tap(bot.HEBREW_TEXT, source))
    assert telegram.named("sendMessage")[-1]["text"] == GeneralModel.text
    assert not claude.requests


def test_translated_text(telegram, source, claude, monkeypatch):
    claude.answer = lambda text: "שלום לכולם"
    run(tap(bot.HEBREW_TEXT, source))
    sent = telegram.named("sendMessage")[-1]
    assert sent["text"] == "שלום לכולם\n\n(מתורגם מאנגלית)"
    monkeypatch.setattr(GeneralModel, "language", "xx")
    run(tap(bot.HEBREW_TEXT, source))
    assert telegram.named("sendMessage")[-1]["text"].endswith("(תרגום אוטומטי)")


def test_long_text_is_translated_in_parts(claude, monkeypatch):
    monkeypatch.setattr(bot, "PART_CHARS", 20)
    cues = [bot.Cue(0, 1, f"Sentence number {n}.") for n in range(5)]
    claude.answer = lambda text: text.replace("Sentence number", "משפט")
    text = asyncio.run(bot.translate_text(cues, bot.Job()))
    assert text.split("\n\n") == ["משפט 0. משפט 1.", "משפט 2. משפט 3.", "משפט 4."]


def test_incomplete_translation_is_asked_for_again(telegram, source, claude, drawn):
    answers = ["1. רק אחת", "הנה:\n1. אחת\n2. שתיים"]
    claude.answer = lambda text: answers[len(claude.requests) - 1]
    run(tap(bot.SUBTITLES, source))
    assert len(claude.requests) == 2
    assert "אחת" in drawn[0] and "שתיים" in drawn[0]
    claude.answer = lambda text: "1. רק אחת"
    run(tap(bot.SUBTITLES, source))
    assert "לא יצא שלם" in telegram.texts()[-1]
    assert len(telegram.named("sendVideo")) == 1


def test_translation_shows_progress_and_can_be_cancelled(telegram, source, claude):
    async def during():
        await wait_for(lambda: any("מתרגם… 50%" in t for t in telegram.texts()))
        await app.process_update(
            Update.de_json({"update_id": 9, **tap_status(bot.CANCEL)}, app.bot)
        )
        await wait_for(lambda: telegram.texts()[-1] == "בוטל.")

    app = None

    def keep(built):
        nonlocal app
        app = built

    claude.answer = translate_lines
    claude.delay = 2
    run(tap(bot.SUBTITLES, source), during=during, on_app=keep)
    assert not telegram.named("sendVideo")
    assert not bot.job_lock.locked()


def test_hanging_request_ends(telegram, source, claude, monkeypatch):
    monkeypatch.setattr(bot, "CLAUDE_TIMEOUT", 1)
    claude.delay = 20
    run(tap(bot.HEBREW_TEXT, source))
    assert "משהו השתבש" in telegram.texts()[-1]
    assert not bot.job_lock.locked()


def test_no_speech_and_no_picture(telegram, site, claude, monkeypatch, tmp_path):
    telegram.files["reel.mp4"] = (site.root / "reel.mp4").read_bytes()
    monkeypatch.setattr(GeneralModel, "text", "")
    for choice in (bot.SUBTITLES, bot.HEBREW_TEXT):
        run(tap(choice, message(video=video())))
        assert "לא נמצא דיבור" in telegram.texts()[-1]
    sound = tmp_path / "sound.m4a"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(site.root / "reel.mp4"), "-vn"]
        + [str(sound)],
        check=True,
    )
    telegram.files["sound"] = sound.read_bytes()
    run(tap(bot.SUBTITLES, message(video=video("sound"))))
    assert "אין תמונה" in telegram.texts()[-1]
    assert not claude.requests


def test_long_video_gets_no_subtitles(telegram, site, claude, monkeypatch):
    data = {"@context": "https://schema.org", "@type": "VideoObject", "name": "Long"}
    data |= {"contentUrl": f"{site.url}/reel.mp4", "duration": "PT20M"}
    page = f'<script type="application/ld+json">{json.dumps(data)}</script>'
    (site.root / "long.html").write_text(page)
    run(tap(bot.SUBTITLES, message(text=f"{site.url}/long.html")))
    assert "עד 10 דקות" in telegram.texts()[-1]
    telegram.files["reel.mp4"] = (site.root / "reel.mp4").read_bytes()
    monkeypatch.setattr(bot, "MAX_SUBTITLES_SECONDS", -1)
    run(tap(bot.SUBTITLES, message(video=video())))
    assert "עד 10 דקות" in telegram.texts()[-1]


def test_picture_and_sound_in_separate_files(site, tmp_path):
    folder = site.root / "dash"
    folder.mkdir(exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-i", str(site.root / "reel.mp4")]
        + ["-f", "dash", str(folder / "reel.mpd")],
        check=True,
    )
    job = RecordingJob()
    video = bot.download(f"{site.url}/dash/reel.mpd", tmp_path, job, picture=True)
    bot.check_has_audio(video.path)
    assert bot.get_picture_size(video.path) == (64, 64)
    percents = [int(re.search(r"(\d+)%", t)[1]) for t in job.shown if "%" in t]
    assert percents == sorted(percents) and percents[-1] == 100


@pytest.mark.parametrize(
    "size, rotation, seconds, expected",
    [
        ("1080x1920", 0, 60, (720, 1280)),
        ("1920x1080", 90, 60, (720, 1280)),  # how phones save a vertical video
        ("1920x1080", 0, 600, (854, 480)),
        ("406x720", 0, 600, (406, 720)),
    ],
)
def test_picture_fits_telegram(
    monkeypatch, tmp_path, size, rotation, seconds, expected
):
    plain, turned = tmp_path / "plain.mp4", tmp_path / "turned.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi"]
        + ["-i", f"testsrc=duration=0.5:size={size}:rate=10"]
        + ["-f", "lavfi", "-i", "sine=duration=0.5", str(plain)],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-display_rotation", str(rotation)]
        + ["-i", str(plain), "-c", "copy", str(turned)],
        check=True,
    )
    monkeypatch.setattr(bot, "get_duration", lambda path: seconds)
    cues = [bot.Cue(0, 0.5, "שלום")]
    output = bot.burn_subtitles(turned, cues, tmp_path, bot.Job())
    assert bot.get_picture_size(output) == expected


def test_make_subtitles():
    def said(*words):
        return [bot.Cue(start, end, f" {text}") for start, end, text in words]

    def texts(words):
        return [cue.text for cue in bot.make_subtitles(words)]

    # A short answer stays with what follows, and a pause divides.
    words = said((0, 0.2, "Yes."), (0.3, 0.5, "Maybe"), (2, 2.2, "later"))
    assert texts(words) == ["Yes. Maybe", "later"]
    script = bot.ass_file(bot.make_subtitles(words), 720, 1280)
    assert spoken_words(script) == [  # each stays for a moment after it is said
        ("0:00:00.00", "0:00:00.30", "[Yes.] Maybe"),
        ("0:00:00.30", "0:00:01.20", "Yes. [Maybe]"),
        ("0:00:02.00", "0:00:02.90", "[later]"),
    ]
    # Whisper can split a word into parts.
    (cue,) = bot.make_subtitles([*said((0, 1, "ב")), bot.Cue(1, 2, "-5")])
    assert cue.text == "ב-5" and bot.word_starts(cue) == [0]
    many = said(*((n * 0.3, n * 0.3 + 0.3, "word") for n in range(100)))
    subtitles = bot.make_subtitles(many)
    assert " ".join(cue.text for cue in subtitles) == " ".join(["word"] * 100)
    for cue, following in zip(subtitles, subtitles[1:], strict=False):
        assert len(cue.text) <= bot.SUBTITLE_CHARS and cue.end <= following.start + 1e-6
    assert texts([]) == []


def test_only_one_model_is_in_memory(site, monkeypatch):
    def load(job):
        assert not whisper.model.model_is_loaded
        return GeneralModel()

    monkeypatch.setattr(bot, "load_general_model", load)
    whisper = FakeModel()
    model = bot.IdleModel(whisper, 60)
    path = site.root / "reel.mp4"
    assert model.transcribe(path, bot.Job()).text == FakeModel.text
    assert whisper.model.model_is_loaded
    heard = model.transcribe_any_language(path, bot.Job(), by_word=False)
    assert heard.text == GeneralModel.text
    assert model.transcribe(path, bot.Job()).text == FakeModel.text


# Deployment


def test_start_is_logged_the_way_auto_deploy_expects(telegram, caplog):
    script = (Path(bot.__file__).parent / "scripts/auto-deploy.sh").read_text()
    caplog.set_level("INFO")
    run()
    assert "Application started" in caplog.messages
    assert "Application started" in script


# Helpers


def test_parse_user_ids():
    assert bot.parse_user_ids("1, 2 3,") == {1, 2, 3}
    assert bot.parse_user_ids("") == frozenset()


def test_find_url():
    def find(text, **extra):
        return bot.find_url(
            Update.de_json(
                {"update_id": 1, "message": message(text=text, **extra)}, None
            ).message
        )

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
    audio = bot.download(f"{site.url}/reel.mp4", workdir, bot.Job())
    assert (audio.path.suffix, audio.title) == (".mp4", "reel")
    if cookies is not None:
        assert bot.COOKIES_FILE.read_text() == cookies


@pytest.mark.parametrize(
    "title, clean",
    [
        ("22K views · 464 reactions | Макс теряем контроль", "Макс теряем контроль"),
        ("1.2M views · 3 comments | שלום | עולם", "שלום | עולם"),
        ("5 views of Rome", "5 views of Rome"),
        ("22K views | Стивен Фрай | Цифровой мир", "Стивен Фрай"),
        ("Цифровой мир", "Цифровой мир"),
    ],
)
def test_clean_title(title, clean):
    assert bot.clean_title(title, "Цифровой мир") == clean
    assert bot.clean_title(clean, None) == clean


def test_login_error_mentions_cookies():
    error = yt_dlp.utils.DownloadError("ERROR: [Instagram] login required")
    assert "cookies.txt" in bot.download_error_text(error)
