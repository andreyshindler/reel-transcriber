# reel-transcriber

A Telegram bot. Send it a video, or a link to an Instagram Reel (or YouTube,
TikTok, or any site yt-dlp supports), and pick what you get back:

- **📝 תמלול**: the transcript. Transcription runs locally on the CPU with
  faster-whisper. Over 3,500 characters it arrives as `transcript.txt`.
- **🎙 הודעה קולית**: the sound of the video as a voice message.
- **🎧 נגן**: the sound as an audio file, which opens in Telegram's music player
  and can be moved back and forth.

Voice messages and audio files, including ones saved from WhatsApp, are transcribed
right away.

While it works, the bot shows the progress and a **✖️ ביטול** button. An hour of
speech takes roughly 40 to 60 minutes on 2 CPUs, and transcripts run one at a time.

Long recordings get a lower quality so they fit Telegram's 50 MB limit: up to about
6 hours as a voice message and 4 hours in the player.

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

## Summaries (optional)

With an `ANTHROPIC_API_KEY` in `.env`, transcripts over 1,000 characters get a
**✨ סיכום** button. Only when you tap it, that transcript is sent to the Claude API,
which is paid and separate from a Claude subscription. After changing `.env`, run
`docker compose up -d`.

`SUMMARY_MODEL` picks the model. The default, Claude Opus 5.6, needs an account with
the standard 30-day data retention. If a safety filter declines a transcript, the API
passes the request to another Claude model.

## Automatic updates

`scripts/auto-deploy.sh` rebuilds and restarts the bot when `main` changes, and once a
week to get the newest yt-dlp. It waits while the bot is working on something. Run it
from cron:

```sh
(crontab -l; echo '*/5 * * * * $HOME/projects/reel-transcriber/scripts/auto-deploy.sh >> $HOME/projects/reel-transcriber/.deploy/deploy.log 2>&1') | crontab -
```

The checkout must be on `main`, and `.deploy/` is created by the first manual run.
If a build fails, the running bot is left alone and the log says why.

## Reading the logs remotely

`sudo ./scripts/setup-log-access.sh` publishes the last 500 log lines and the deploy
log at `/reel-transcriber/logs`, behind a password. It needs nginx with HTTPS on the
same server, and prints the one line to add to its configuration. The page is
read-only and refreshes every minute. The logs include the links people send.

To remove the access, delete that line and reload nginx.

## Maintenance

- **Downloads stop working:** sites change often. Get the newest yt-dlp without
  waiting for the weekly update: `docker compose build --no-cache && docker compose up -d`.
- **Too slow:** set `WHISPER_MODEL=small` or `medium` in `.env`, then run
  `docker compose up -d`. Both are less accurate, above all in Hebrew.

## Tests

```sh
pip install -r requirements.txt pytest
pytest
```

They need ffmpeg, but no network, token or model.
