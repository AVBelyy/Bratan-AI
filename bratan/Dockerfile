FROM python:3.15-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /bin/uv
COPY requirements.in .
RUN uv pip install --system --no-cache -r requirements.in
COPY bratan_ai ./bratan_ai
CMD ["python", "-m", "bratan_ai"]
