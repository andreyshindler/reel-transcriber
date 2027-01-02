# reel-transcriber

A Telegram bot. Send it a video, or a link to an Instagram Reel (or YouTube,
TikTok, or any site yt-dlp supports), and pick what you get back:

- **📝 תמלול**: the transcript. Transcription runs locally on the CPU with
  faster-whisper. Over 3,500 characters it arrives as `transcript.txt`.
- **🎙 הודעה קולית**: the sound of the video as a voice message, with the title and
  the name of whoever posted it below. Up to 4 minutes it stays under 1 MB,
  because Telegram draws the sound wave only for small files.
- **🎧 נגן**: the sound as an audio file, which opens in Telegram's music player
  and can be moved back and forth.
- **🇮🇱 תרגום לעברית**: the video with Hebrew subtitles drawn on it (up to 10 minutes),
  which mark each word as it is said, or what is said in it as Hebrew text. This needs a Claude subscription, see below.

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

## Summaries and translations (optional)

Transcripts over 1,000 characters can get a **✨ סיכום** button, and videos a
**🇮🇱 תרגום לעברית** button. They use Claude Code with your own Claude subscription, so
there is no separate payment, but they count towards the limits of your plan. Only when
you tap the button, that transcript is sent to Anthropic.

The default model is meant for Hebrew and garbles other languages, so translations use
a general one. It is downloaded the first time (about 1.6 GB), and leaves memory right
after each transcription.

1. Run `docker exec -it reel-transcriber claude setup-token`, open the link it shows,
   and paste the code back. The token is valid for a year.
2. Put it in `.env` as `CLAUDE_CODE_OAUTH_TOKEN`, then run `docker compose up -d`.

The token gives access to your subscription: never commit or share it. Keep the bot
private too. To let other people use these buttons, Anthropic requires an API key instead.

## Automatic updates

`scripts/auto-deploy.sh` rebuilds and restarts the bot when `main` changes, and once a
week to get the newest yt-dlp. It waits while the bot is working on something. Run it
from cron:

```sh
(crontab -l; echo '*/5 * * * * $HOME/projects/reel-transcriber/scripts/auto-deploy.sh >> $HOME/projects/reel-transcriber/.deploy/deploy.log 2>&1') | crontab -
```

The checkout must be on `main`, and `.deploy/` is created by the first manual run.

If a build fails, the running bot is left alone. If the new version does not connect to
Telegram, the previous one comes back (also after changes to `docker-compose.yml`, which
are not undone). The first user in `ALLOWED_USER_IDS` gets a message on Telegram about
each update, without a sound, and one about each problem. To see that messages arrive:

```sh
./scripts/auto-deploy.sh --test-alert
```

## Reading the logs remotely

`sudo ./scripts/setup-log-access.sh` publishes the last 500 log lines, the deploy
log and a day of memory use at `/reel-transcriber/logs`, behind a password. It needs nginx with HTTPS on the
same server, and prints the one line to add to its configuration. The page is
read-only and refreshes every minute. The logs include the links that failed, and the
names of the containers and programs that use the most memory, but no transcripts.

On the server, `logs/bot.log` survives updates, and `.deploy/memory.log` has about a
month of memory use, a line every 5 minutes.

To remove the access, delete that line and reload nginx.

## Maintenance

- **Downloads stop working:** sites change often. Get the newest yt-dlp without
  waiting for the weekly update: `docker compose build --no-cache && docker compose up -d`.
- **Too slow:** set `WHISPER_MODEL=small` or `medium` in `.env`, then run
  `docker compose up -d`. Both are less accurate, above all in Hebrew.

- **Memory:** the model takes about 2 GB, so it stays in memory only for 10 minutes
  after the last transcription. Loading it again adds a few seconds to the next one.
  `MODEL_IDLE_MINUTES` in `.env` changes the time.

## Tests

```sh
pip install -r requirements.txt pytest
pytest
```

They need ffmpeg, but no network, token or model.
