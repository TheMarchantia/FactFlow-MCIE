# FactFlow (MCIE) — Multimodal Claim Intelligence Engine

**FactFlow** is an on-screen, real-time fact-checking assistant for Android designed around a single goal: *verify what you watch, without leaving it.*

While browsing short-form videos (Instagram Reels, YouTube Shorts, news clips), a floating overlay bubble captures a short clip of screen + audio with a single tap-to-start / tap-to-stop flow, sends it to an asynchronous Python FastAPI backend, runs multimodal preprocessing and claim intelligence (**MCIE**), and returns a search-grounded verdict (`TRUE`, `FALSE`, `MISLEADING`, or `INCONCLUSIVE`) with confidence scores, concise summaries, and verifiable source links right over the active app.

**Team:** Shreyas Padwal · Sahil Naik · Sarthak Mhatre  
**Guide:** Ms. Nikita Saindane

---

## 1. System Architecture

```text
Android Client (Kotlin & Jetpack Compose)
  ├── Floating Overlay Bubble (SYSTEM_ALERT_WINDOW)
  ├── Foreground Capture Service (MediaProjection + AudioRecord / Internal Audio)
  └── Dashboard, History, What's Upcoming & Runtime Settings UI
          │
          │  HTTPS / REST (LAN or Cloudflare Tunnel reverse proxy)
          ▼
FastAPI Backend (Python 3.11, Uvicorn, SQLAlchemy + SQLite)
  ├── Ingestion & Polling: /api/v1/clips, /api/v1/captures, /status, /verdict, /history
  ├── Live Evaluator Web UI: /dashboard, /api/v1/dashboard/{stats,live,clip}
  │
  ├── 1. Preprocessing Pipeline
  │     ├── FFmpeg (16 kHz audio demux + keyframe extraction)
  │     ├── Whisper.cpp (offline speech-to-text, optional graceful fallback)
  │     └── PaddleOCR (on-screen caption & banner text extraction)
  │
  ├── 2. MCIE — Multimodal Claim Intelligence Engine (backend/app/mcie/)
  │     ├── timeline_alignment.py & context_builder.py
  │     ├── visual_context.py (Gemini Vision scene description)
  │     ├── explicit_claim_detector.py (spaCy + rule-based detection)
  │     ├── implied_claim_detector.py (LLM-assisted implicit/contextual claims)
  │     ├── claim_ranker.py, entity_extraction.py, verification_target_selector.py
  │     └── confidence_estimator.py
  │
  ├── 3. VPG — Verification Package Generator (backend/app/vpg/)
  │     └── query_generator.py, keyframe_selector.py, metadata_attachment.py
  │
  └── 4. External Reasoning (backend/app/reasoning/gemini_client.py)
        └── Google Gemini API + Google Search Grounding (strict JSON schema + URLs)
                │
                ▼
      SQLite Relational Storage (clips → claims → verification_packages → verdicts)
```

---

## 2. Implemented Features

### Android Client (`android/`)
* **Floating Overlay Bubble (`BubbleService`, `BubbleComposeView`):** System-level Compose overlay with live visual states (ready, recording, processing, verdict color rings) and expandable quick-summary + full-report popups.
* **Non-Root Screen & Audio Capture (`CaptureService`, `AudioCaptureManager`, `InternalAudioRecorder`):** Hardware screen capture via `MediaProjection` paired with microphone/internal audio capture.
* **Your Activity Dashboard (`MainActivity`):** Displays total processed clips, proportional distribution bar, and live verdict counts (`True`, `Misleading`, `False`) synced with `/api/v1/dashboard/stats`.
* **Full History & Sharing (`HistoryScreen`, `FactCheckShareHelper`):** Browse past verifications, inspect source citations, and share formatted fact-check summaries.
* **In-App Settings (`SettingsScreen`, `FactFlowApp`):** Dynamically configure the **Backend URL** (localhost emulator, LAN IP, or `https://*.trycloudflare.com` tunnel), toggle **Google Search Grounding**, select the Gemini model (`gemini-flash-lite-latest`, `gemini-3.5-flash`, `gemini-3.8-flash`), or provide a custom API key at runtime—without recompiling.
* **What's Upcoming (`WhatsUpcomingScreen`):** Roadmap view outlining Phase-2 capabilities (deepfake/voice-clone forensics, semantic caching, on-device SLM pre-filtering).

### FastAPI Backend (`backend/`)
* **Async Pipeline Orchestration (`routes.py`, `main.py`):** Non-blocking multipart clip/capture ingestion (`202 Accepted`) with stage tracking (`speech` → `mcie` → `vpg` → `reasoning` → `completed`).
* **Local Multimodal Preprocessing:** FFmpeg audio/keyframe splitting, local Whisper.cpp speech transcription (with automatic OCR-only fallback if unconfigured), and PaddleOCR text extraction.
* **Full MCIE + VPG + Grounded Reasoning:** Combines explicit spaCy/lexical rules, Gemini Vision visual context, and LLM-assisted implied-claim extraction with early-exit optimization before dispatching a compact verification package to Gemini with Search Grounding.
* **Live Web Dashboard (`/dashboard`):** Interactive visual pipeline inspector showing live clip telemetry, extracted keyframes, transcripts, OCR text, and verdicts.
* **4-Table Relational Persistence (`schemas.py`, `session.py`):** Normalized SQLite schema tracking `clips`, `claims`, `verification_packages`, and `verdicts`.

---

## 3. Remote Device Connectivity (Cloudflare Tunnel)

Physical Android phones on mobile data or separate Wi-Fi networks can connect securely to a locally hosted backend using a **Cloudflare Quick Tunnel** (`cloudflared`), with zero router port forwarding:

```powershell
# Terminal 1: Start FastAPI backend on port 8000
cd backend
.\run_factflow_backend.bat

# Terminal 2: Expose port 8000 over HTTPS
cloudflared tunnel --url http://localhost:8000
```

Copy the generated `https://*.trycloudflare.com` URL and paste it directly into **FactFlow → Settings → Backend URL** on any Android device.

---

## 4. Test Suite (`backend/tests/`)

Automated backend tests cover API helpers, capture routes, preprocessing, OCR, MCIE context/improvements, pipeline integration, and dashboard endpoints:
* `test_api_helpers.py`
* `test_capture.py`
* `test_captures_route.py`
* `test_context_builder.py`
* `test_dashboard.py`
* `test_mcie_improvements.py`
* `test_ocr.py`
* `test_pipeline.py`
* `test_preprocessing.py`

Run tests from `backend/` with your virtual environment active:
```powershell
pytest
```

---

## 5. Getting Started

See **[`HOW_TO_RUN.md`](./HOW_TO_RUN.md)** for the full step-by-step setup guide covering Python 3.11, FFmpeg, `run_factflow_backend.bat`, Gemini API keys, optional Whisper.cpp, Cloudflare Tunnel, Android Studio, and Git workflow.
