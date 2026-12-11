FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY core/ ./core/
COPY fastapi_app/ ./fastapi_app/

# Render / Hugging Face Spaces / Railway inject PORT automatically
ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn fastapi_app.main:app --host 0.0.0.0 --port ${PORT}"]
