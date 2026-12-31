# reel-transcriber

A Telegram bot. Send it a video, or a link to an Instagram Reel (or YouTube,
TikTok, or any site yt-dlp supports), and pick what you get back:

- **📝 תמלול**: the transcript. Transcription runs locally on the CPU with
  faster-whisper. Over 3,500 characters it arrives as `transcript.txt`.
- **🎙 הודעה קולית**: the sound of the video as a voice message.

Telegram lets bots download files of up to 20 MB. For a bigger video, send a link.

## Setup

1. Create a bot with [@BotFather](https://t.me/BotFather) and copy its token.
2. Get your Telegram ID from [@userinfobot](https://t.me/userinfobot).
3. On the server:

   ```sh
   git clone https://github.com/andreyshindler/reel-transcriber.git ~/projects/reel-transcriber
   cd ~/projects/reel-transcriber
   cp .env.example .env     # fill in the token and your ID
   touch cookies.txt        # must exist before the first start
   docker compose up -d --build
   docker logs -f reel-transcriber
   ```

The first start downloads the model (about 1.6 GB). The bot answers once the log
says `Model ready, polling Telegram`.

## Instagram cookies

If Instagram refuses a download, give the bot a login:

1. Log in to Instagram in a browser with a **secondary** account. Instagram may
   restrict accounts used this way.
2. Export the cookies with the "Get cookies.txt LOCALLY" extension (Netscape format).
3. Put the contents in `cookies.txt` on the server, then run
   `docker compose restart`.

Cookies are a login: never commit or share them. Git ignores `cookies.txt`.

## Maintenance

- **Downloads stop working:** sites change often. Get the newest yt-dlp with
  `docker compose build --no-cache && docker compose up -d`.
- **Too slow:** set `WHISPER_MODEL=small` or `medium` in `.env`, then run
  `docker compose up -d`. Both are less accurate, above all in Hebrew.

## Tests

```sh
pip install -r requirements.txt pytest
pytest
```

They need ffmpeg, but no network, token or model.
