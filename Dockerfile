FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU-only torch keeps the image far smaller than the default CUDA wheel.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt ./requirements.txt
COPY PageIndex/requirements.txt ./PageIndex/requirements.txt
RUN pip install -r requirements.txt -r PageIndex/requirements.txt \
 && python -m nltk.downloader -d /usr/share/nltk_data punkt punkt_tab

COPY . .

# The snippet sandbox runs as this unprivileged user.
RUN useradd --create-home app && mkdir -p /app/cache && chown -R app /app/cache
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
