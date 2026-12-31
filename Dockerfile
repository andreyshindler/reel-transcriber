FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV HF_HOME=/models \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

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
