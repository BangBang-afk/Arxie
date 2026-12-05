# Arxie — zero-dependency image (no pip installs).
FROM python:3.13-slim

WORKDIR /app
COPY server.py ./
COPY rc ./rc
COPY static ./static
COPY fixtures ./fixtures

ENV PYTHONDONTWRITEBYTECODE=1 \
    RC_HOST=0.0.0.0 \
    RC_PORT=8765

EXPOSE 8765
CMD ["python", "server.py"]
