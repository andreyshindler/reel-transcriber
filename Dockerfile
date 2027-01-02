FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fonts-noto-core \
    && rm -rf /var/lib/apt/lists/*

ENV HF_HOME=/models \
    PYTHONUNBUFFERED=1

# The font of the subtitles. Without it they would be drawn as empty boxes.
RUN test -f /usr/share/fonts/truetype/noto/NotoSansHebrew-Bold.ttf

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Claude Code comes with claude-agent-sdk. This makes "claude setup-token" easy to run.
RUN ln -s "$(python -c 'import claude_agent_sdk as c; print(c.__path__[0])')/_bundled/claude" \
        /usr/local/bin/claude \
    && claude --version

# Sites change often, so auto-deploy.sh changes this every week to get the newest
# yt-dlp. Docker would otherwise reuse the old layer forever.
ARG YT_DLP_WEEK
RUN pip install --no-cache-dir --upgrade "yt-dlp[default,deno,curl-cffi]"

COPY bot.py .
# Fail the build, and not the running bot, if a new package version is broken.
RUN python -c "import bot"

# Lets auto-deploy.sh clean up old images of this project only.
LABEL project=reel-transcriber

CMD ["python", "bot.py"]
