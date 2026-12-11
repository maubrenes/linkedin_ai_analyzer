FROM python:3.12-slim

# Non-root user required by Hugging Face Spaces
RUN useradd -m -u 1000 user

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user core/ ./core/
COPY --chown=user:user fastapi_app/ ./fastapi_app/

USER user

# Hugging Face Spaces defaults to port 7860 (still honors PORT override on other hosts)
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn fastapi_app.main:app --host 0.0.0.0 --port ${PORT}"]
