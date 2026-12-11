FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dépendances système légères pour matplotlib / lxml
RUN apt-get update && apt-get install -y --no-install-recommends \
    libxml2 \
    libxslt1.1 \
    libfreetype6 \
    libpng16-16 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY config.yaml ./
COPY scanner ./scanner

RUN mkdir -p state docs/charts data/universe data/cache

ENTRYPOINT ["python", "-m", "scanner"]
CMD ["--region", "all", "--timeframe", "1d"]
