FROM python:3.15-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.in .
# Python compiles what it loads at every start, for about 10 s on HA Green, unless the image has it
# compiled. What the packages load stays in Docker's cache while only the app changes.
RUN --mount=from=ghcr.io/astral-sh/uv:0.13.13,source=/uv,target=/bin/uv \
    uv pip install --system --no-cache -r requirements.in && PYTHONDONTWRITEBYTECODE= python -c \
    "import babel, cryptography.hazmat.primitives.ciphers.aead, numpy, pymicro_wakeword, \
    pysilero_vad, requests, starlette.applications, uvicorn.main, websockets.asyncio.client"
COPY bratan_ai ./bratan_ai
RUN python -m compileall -q bratan_ai
CMD ["python", "-m", "bratan_ai"]
