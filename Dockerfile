# Production-ready container for Cloud Run
FROM python:3.10-slim

# Prevent Python from buffering stdout/stderr (better logs)
ENV PYTHONUNBUFFERED=1 \
	PORT=8080

WORKDIR /app

# Install Python dependencies first (leverage Docker layer caching)
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# If you plan to use speech/audio or Selenium features in Cloud Run,
# you likely need system packages like ffmpeg and Chromium. Uncomment
# the following lines if those endpoints are required:
# RUN apt-get update \
#   && apt-get install -y --no-install-recommends ffmpeg chromium chromium-driver \
#   && rm -rf /var/lib/apt/lists/*

# Copy the application code
COPY . .

# Cloud Run sends traffic to $PORT
EXPOSE 8080

# Use gunicorn for production; it will import the Flask app as app:app
# The -w flag sets worker processes; tune based on CPU limits.
CMD ["gunicorn", "-b", ":8080", "-w", "2", "app:app"]