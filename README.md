# SkillForge AI

Full‑stack learning and career assistant built on Flask + Firebase + Gemini AI with a single‑page frontend (`index.html`). It provides resume analysis, interview practice, quiz generation, learning roadmaps, job search aggregation, speech features, and a Contact & Report channel.

The backend exposes a clean JSON API and serves the SPA. It’s production‑ready with a Dockerfile for Cloud Run.

## Features

- Authentication and Profiles (Firebase Auth + Firestore)
- Resume Analyzer (PDF/DOCX → AI insights, ATS score)
- Interview Practice (question generation + answer evaluation)
- AI Quiz (topic/difficulty configurable)
- Learning Roadmaps (compact, phase‑based plans)
- Job Search Aggregation (Indeed, LinkedIn, Naukri, Unstop; best‑effort scraping)
- Speech: Speech‑to‑Text (ffmpeg + SpeechRecognition) and Text‑to‑Speech (gTTS)
- Contact & Report (stores in Firestore or local fallback; optional email notifications)
- Health check and debug diagnostics (ffmpeg)

## Project layout

- `app.py` — Flask API server, static file hosting, and integrations
- `index.html` — Single‑page frontend (Tailwind CDN with local fallbacks, Firebase Web SDK)
- `requirements.txt` — Python dependencies
- `Dockerfile` — Production image for Cloud Run (gunicorn on port 8080)
- `firebase-credentials.json` — Local dev creds (optional; prefer env var)
- `uploads/` — Local storage for resumes and contact fallbacks

## Prerequisites

- Python 3.10+
- Firebase project with a Service Account JSON (Auth/Firestore/Storage)
- Gemini API Key (Google Generative AI)
- For speech/audio endpoints: ffmpeg installed and on PATH
- For Selenium scraping (optional): Chromium + chromedriver in the image (see Dockerfile comments)

## Configuration (Environment variables)

- `GEMINI_API_KEY` — Google Generative AI key
- `FIREBASE_CREDS_BASE64` — Base64‑encoded service account JSON (preferred for Cloud Run)
- `FIREBASE_CRED_PATH` — Path to credentials file (defaults to `firebase-credentials.json`)
- `SUPPORT_EMAIL` — Destination for Contact & Report emails (default `skillforgeai.ai@gmail.com`)
- `SMTP_HOST`, `SMTP_PORT` (587), `SMTP_USER`, `SMTP_PASS`, `SMTP_USE_TLS` (true), `SMTP_FROM` — Enable email notifications
- `PORT` — Server port (Cloud Run uses 8080)

Secrets best practice: don’t commit credential files. Prefer `FIREBASE_CREDS_BASE64` in deployment.

## Run locally

You can use the VS Code task “Run Flask app” or run manually.

Optional PowerShell steps:

```powershell
# Create & activate a venv (Windows)
python -m venv .venv
.\.venv\Scripts\Activate

# Install deps and run the server
pip install -r requirements.txt
$env:GEMINI_API_KEY = "<your_api_key>"
# Either set FIREBASE_CREDS_BASE64 or place firebase-credentials.json in project root
python app.py
```

Open http://localhost:8080. The SPA is served from `/` and talks to the API on the same origin.

## Authentication model

- The frontend signs in with Firebase (Web SDK) and obtains an ID token.
- Authenticated API calls send: `Authorization: Bearer <FIREBASE_ID_TOKEN>`.
- The backend verifies tokens via Firebase Admin and injects `request.user_id`.

## API reference (high level)

Auth & Users
- POST `/api/auth/signup` — Create user (server‑side convenience; frontend still uses Firebase Auth)
- POST `/api/auth/login` — Best‑effort last_login update
- POST `/api/auth/refresh` — Returns a custom token to refresh on the client
- GET `/api/users/me` — Get profile (requires auth)
- PUT/PATCH `/api/users/me` — Update whitelisted fields
- POST `/api/users/bootstrap` — Idempotent profile create/merge right after signup

Interview
- POST `/api/interview/generate-questions` — Gemini‑generated questions by role/topic/difficulty
- POST `/api/interview/evaluate-answer` — Score an answer (accuracy, confidence, feedback)
- POST `/api/interview/save-result` — Persist a summarized result
- GET `/api/interview/results?limit=10` — List recent results

Resume Analyzer
- POST `/api/resume/analyze` — Upload PDF/DOCX; returns scores, strengths/weaknesses, summary
- GET `/api/resumes` — List uploaded resumes (if you wire uploads)
- GET `/api/resumes/{id}` — Get signed download URL
- DELETE `/api/resumes/{id}` — Delete resume & storage object

Quiz
- POST `/api/quiz/generate` — MCQ set for a topic & difficulty
- POST `/api/quiz/submit` — Score answers and return breakdown

Learning Roadmap
- POST `/api/roadmap/generate` — Compact, phase‑based plan with topics/resources/milestones

Jobs
- GET `/api/jobs/search?query=python&location=remote&sources=indeed,naukri,linkedin,unstop&limit=60&page=1&page_size=30` — Aggregated listings; best‑effort external apply URL resolution

Speech
- POST `/api/speech/recognize` — Web audio → text (requires ffmpeg)
- POST `/api/speech/synthesize` — Text → base64 mp3 (gTTS)

Contact & Health
- POST `/api/contact/report` — Accepts feedback/bug reports (auth optional)
- GET `/api/health` — Health status for Firebase/Gemini
- GET `/api/debug/ffmpeg` — ffmpeg/ffprobe detection and version info

All user‑specific routes require a valid Firebase ID token.

## Frontend (index.html)

- Single file SPA with Tailwind CDN, Lucide icons, and Chart.js (loaded on demand)
- Firebase Web SDK 11.x (modular) — auth state drives UI
- Graceful fallbacks for auth UI spacing even if CDN hiccups
- Pages: Home, Login/Signup/Forgot, Profile, Resume Analyzer, Interview, Quiz, Job Explore, Roadmaps, Contact & Report

## Deployment (Cloud Run)

The included Dockerfile is tuned for Cloud Run:

- Python 3.10‑slim, installs `requirements.txt`
- Exposes `8080` and runs `gunicorn -w 2 -b :8080 app:app`
- Optional apt packages (ffmpeg, chromium, chromium-driver) are commented — uncomment if you need audio/Selenium in production

Typical steps (gcloud not shown as commands here):

1) Build and push the image to Artifact Registry
2) Deploy to Cloud Run with environment variables:
   - `PORT=8080`
   - `GEMINI_API_KEY` and `FIREBASE_CREDS_BASE64`
   - Optional SMTP variables for email notifications
3) Set min instances/concurrency to taste; allow unauthenticated if serving the SPA publicly

## Dependencies

See `requirements.txt` for the full list, including:

- Flask, flask-cors, gunicorn
- firebase-admin, google-cloud-storage
- google-generativeai (Gemini)
- SpeechRecognition, pydub, gTTS
- PyPDF2, docx2txt, python-docx
- beautifulsoup4, requests, selenium, lxml
- python-dotenv, Pillow

## Troubleshooting

- ffmpeg errors (speech): Install ffmpeg and ensure it’s on PATH. Use `/api/debug/ffmpeg` to verify.
- Firebase not initialized: ensure `FIREBASE_CREDS_BASE64` is set or `firebase-credentials.json` exists.
- 401 INVALID_TOKEN/TOKEN_EXPIRED: the frontend must refresh `getIdToken(true)` and retry.
- Gemini empty/truncated responses: the backend enforces JSON mode with retries and repairs; check logs for `finish_reason` diagnostics.
- 413 File too large: resume uploads are limited to 10MB.
- Firestore NOT_FOUND: some endpoints soft‑fallback when the database isn’t provisioned (not an app crash).

## Security notes

- Never commit secrets. Use environment variables or Cloud Run secrets.
- CORS is open by default (`*`) for simplicity; restrict in production if frontend is hosted separately.
- Validate inputs on client and server; large text inputs are clamped in prompts to reduce risk and cost.

---

Happy forging! The SPA is served at `/`, and the API under `/api/*`. Example: `GET /api/health` should return a simple healthy status.

