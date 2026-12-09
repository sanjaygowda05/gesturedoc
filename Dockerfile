# Hosted, read-only demo of GestureDoc (for Render or any Docker host). See DEPLOY.md.
FROM python:3.12-slim

# fonts for Kannada, Hindi, Tamil, Telugu and Gujarati PDFs
RUN apt-get update && apt-get install -y --no-install-recommends fonts-noto-core && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# train the public-dataset models while building, so visitors can use them at once
RUN python -c "from backend import ml, motion; ml.train(include_public=True); motion.train()" && chmod -R a+rwX /app/data

ENV GESTUREDOC_DEMO=1
EXPOSE 7860
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
