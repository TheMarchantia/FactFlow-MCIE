# FactFlow (MCIE) — How to Run This Project

This guide covers running **FactFlow** end-to-end on Windows—from a fresh machine through running the FastAPI backend, optionally exposing it over HTTPS with **Cloudflare Tunnel** for physical phones, and launching the Android app.

GitHub repository: **https://github.com/TheMarchantia/FactFlow-MCIE**

This guide has two parts:
* **Part 1** — Get the backend, tunnel, and Android app running.
* **Part 2** — Day-to-day Git workflow and secret safety rules.

---

# PART 1 — Getting the Project Running

## 0. Prerequisites

| Tool | Version / Notes | Why |
|---|---|---|
| **Git** | Any recent version | Clone and push updates to GitHub. |
| **Python** | **3.11.9 specifically** | `paddleocr==2.7.3` and `paddlepaddle==2.6.2` require Python 3.11 + `numpy<2` for reliable Windows wheel compatibility. |
| **FFmpeg** | Any recent Windows build | Backend invokes `ffmpeg` / `ffprobe` CLI binaries directly to extract audio and keyframes. |
| **Gemini API Key** | Free via Google AI Studio | Used for MCIE visual context / implied claims and search-grounded verdict reasoning. Without a key, clips still complete with `INCONCLUSIVE`. |
| **Whisper.cpp (`whisper-cli`)** | *Optional* | Enables local speech-to-text transcription. If omitted, the pipeline gracefully runs OCR + visual context only. |
| **Cloudflare Tunnel (`cloudflared`)** | *Optional (recommended for physical phones)* | Exposes `http://localhost:8000` over HTTPS (`*.trycloudflare.com`) so any physical phone can connect without router port forwarding. |
| **Android Studio** | Current stable | Build and run the Android client (or install the APK on an emulator / device API 29+). |

---

## 1. Install Git

1. Download from **git-scm.com/download/win** and install with default options.
2. Verify in a new terminal:
   ```powershell
   git --version
   ```
3. Configure your Git identity once:
   ```powershell
   git config --global user.name "Your Name"
   git config --global user.email "your.email@example.com"
   ```

---

## 2. Install Python 3.11.9

1. Download the **Windows installer (64-bit)** from **python.org/downloads/release/python-3119**.
2. On the first installer screen, check **"Add python.exe to PATH"**.
3. Verify in a **new** terminal:
   ```powershell
   py -0
   ```
   Confirm `-3.11` appears in the output.

---

## 3. Install FFmpeg

1. Download the **"release essentials"** build from **gyan.dev/ffmpeg/builds**.
2. Extract it to a permanent folder (e.g., `C:\ffmpeg`) so `C:\ffmpeg\bin\ffmpeg.exe` and `ffprobe.exe` exist.
3. Add `C:\ffmpeg\bin` to **System Environment Variables → Path**.
4. Verify in a **new** terminal:
   ```powershell
   ffmpeg -version
   ffprobe -version
   ```

---

## 4. Clone the Repository

Avoid OneDrive-synced folders for active Git clones if possible (e.g., use `C:\Dev\`):

```powershell
mkdir C:\Dev -ErrorAction SilentlyContinue
cd C:\Dev
git clone https://github.com/TheMarchantia/FactFlow-MCIE.git
```

This creates:
```text
FactFlow-MCIE\
  backend\
  android\
  README.md
  HOW_TO_RUN.md
  .gitignore
```

---

## 5. Backend Setup (Automated or Manual)

### Option A — Quick Setup via `run_factflow_backend.bat` (Recommended)
1. Create `C:\Dev\FactFlow-MCIE\backend\.env` (this file is gitignored):
   ```env
   GEMINI_API_KEY=your-key-here
   # Optional:
   # FACTFLOW_GEMINI_MODEL=gemini-flash-lite-latest
   # FACTFLOW_WHISPER_BIN=C:\whisper\whisper-cli.exe
   # FACTFLOW_WHISPER_MODEL=C:\whisper\ggml-base.en.bin
   ```
2. Double-click or run `backend\run_factflow_backend.bat`. It automatically:
   * Creates a Python 3.11 virtual environment (`venv`) if missing
   * Activates `venv`
   * Loads `backend\.env`
   * Launches `uvicorn app.main:app --reload --host 0.0.0.0`

*(On the very first run after `venv` creation, install dependencies inside `(venv)` as shown in Option B below.)*

### Option B — Manual Virtualenv & Dependency Setup
```cmd
cd C:\Dev\FactFlow-MCIE\backend
py -3.11 -m venv venv
venv\Scripts\activate
python --version
```
Confirm it prints `Python 3.11.x`, then install packages and the spaCy English model:
```cmd
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

---

## 6. Configure Gemini API Key

1. Create a free API key at **aistudio.google.com/apikey**.
2. Put it in `backend\.env` (`GEMINI_API_KEY=...`) **or** set it in your terminal/Windows User Environment Variables.
3. Optional model override (defaults to `gemini-flash-lite-latest`):
   ```cmd
   set FACTFLOW_GEMINI_MODEL=gemini-flash-lite-latest
   ```
   *(You can also switch models or enter a personal API key directly inside the Android app's **Settings** screen.)*

**If `GEMINI_API_KEY` is omitted:** The pipeline still runs end-to-end without crashing and saves an `INCONCLUSIVE` verdict.

---

## 7. (Optional) Configure Whisper.cpp for Speech-to-Text

Without Whisper.cpp, FactFlow gracefully falls back to on-screen OCR + visual context only. To enable spoken audio transcription:

1. Download a Windows release binary (`whisper-bin-x64.zip`) from **github.com/ggml-org/whisper.cpp/releases** and extract to `C:\whisper`.
2. Download a GGML model (e.g., `ggml-base.en.bin`) from **huggingface.co/ggerganov/whisper.cpp** into `C:\whisper`.
3. Add these variables to `backend\.env` (or System/User Environment Variables):
   ```env
   FACTFLOW_WHISPER_BIN=C:\whisper\whisper-cli.exe
   FACTFLOW_WHISPER_MODEL=C:\whisper\ggml-base.en.bin
   ```

---

## 8. PaddleOCR First-Run Note

`paddleocr==2.7.3` is installed automatically by `requirements.txt`. On the **first clip processed**, PaddleOCR downloads ~10–15 MB of detection/recognition weights from `paddleocr.bj.bcebos.com` and caches them locally. Make sure your PC has internet access for that first test run.

---

## 9. What Happens When a Clip Is Processed

Every uploaded clip/capture runs asynchronously through:
1. **Preprocessing (`app/preprocessing/`):** FFmpeg audio extraction & keyframe sampling → optional Whisper.cpp speech transcript → PaddleOCR on-screen text extraction.
2. **MCIE (`app/mcie/`):** Timeline alignment → Context builder → Gemini Vision scene description (`visual_context.py`) → Rule-based explicit claim detection (`explicit_claim_detector.py`) & LLM-assisted implied claim detection (`implied_claim_detector.py`) → Claim ranking, entity extraction, target selection, and confidence estimation.
3. **VPG (`app/vpg/`):** Search query generation, keyframe selection, and metadata attachment.
4. **Reasoning (`app/reasoning/gemini_client.py`):** Gemini API call (with optional Google Search Grounding) returning structured JSON (`TRUE`, `FALSE`, `MISLEADING`, `INCONCLUSIVE`), confidence score, summaries, and source URLs—saved in SQLite (`clips`, `claims`, `verification_packages`, `verdicts`).

---

## 10. Run & Verify the Backend

Start the server:
```powershell
cd C:\Dev\FactFlow-MCIE\backend
.\run_factflow_backend.bat
```
Or manually with `(venv)` active:
```cmd
uvicorn app.main:app --reload --host 0.0.0.0
```

Verify in your browser:
* **Live Visual Dashboard:** `http://localhost:8000/dashboard`
* **Interactive API Docs:** `http://localhost:8000/docs`

### Connect Physical Phones via Cloudflare Tunnel (Optional)
To use your laptop as the backend for **any Android device** over mobile data or another Wi-Fi network:
```powershell
winget install --id Cloudflare.cloudflared
cloudflared tunnel --url http://localhost:8000
```
Copy the generated `https://<random-name>.trycloudflare.com` URL. *(You will paste this directly into the app's **Settings** screen—no code changes needed.)*

---

## 11. Android Studio Setup & Running the App

1. Open **Android Studio** → **Open** → select **`C:\Dev\FactFlow-MCIE\android`** specifically.
2. Let Gradle sync complete (Android Studio generates `local.properties` automatically).
3. Select an Android **Emulator** or physical **Android device (API 29+)** and click **Run**.
4. **Configure Backend URL (if using a physical device or Cloudflare Tunnel):**
   * On the home screen, tap the **Settings** gear icon in the top-right.
   * Enter your **Backend URL** (`http://10.0.2.2:8000` is already default on emulators; paste `http://<your-PC-LAN-IP>:8000` on local Wi-Fi, or your `https://*.trycloudflare.com` Cloudflare Tunnel URL for remote access).
   * Optionally toggle **Google Search Grounding**, select your Gemini model, or set a custom Gemini API key, then tap **Test Connection** & **Save**.
5. **Enable the Floating Bubble:**
   * Tap **"Enable bubble"** on the main card.
   * Grant **Overlay (`SYSTEM_ALERT_WINDOW`)**, **Notifications**, **Microphone**, and **Screen Capture (`MediaProjection`)** permissions when prompted.

*(Note: For generating a custom-signed release APK locally, configure `android/keystore.properties` or `FACTFLOW_KEYSTORE_*` environment variables—see `android/app/build.gradle.kts`.)*

---

## 12. Testing the App End-to-End

1. Open any short-form video app (Reels, Shorts, news clip) while the floating bubble is visible.
2. **Tap the bubble once** → turns red while recording screen + audio.
3. **Tap it again** → stops capture, uploads to FastAPI, and polls status (`speech` → `mcie` → `vpg` → `reasoning`).
4. **View Verdict:** When complete, the bubble displays the verdict color and popup card with **Claim**, **Verdict**, **Confidence**, **Short/Detailed Summary**, and **Sources**.
5. On the home screen, check **YOUR ACTIVITY** for live processed clip stats, **History** for past verifications, and **What's upcoming** for the Phase-2 roadmap.

---

# PART 2 — Git Workflow & Secret Safety

## Branch & Pull Request Workflow
Keep `main` stable by working on feature branches:

```powershell
cd C:\Dev\FactFlow-MCIE
git checkout main
git pull
git checkout -b my-feature-branch
```
After editing:
```powershell
git status
git add -A
git commit -m "Describe your change clearly"
git push -u origin my-feature-branch
```
Then open a **Pull Request** on GitHub.

## ⚠️ Never Commit Secrets or Runtime Artifacts
Never commit:
* `backend/.env` or hardcoded `GEMINI_API_KEY` values
* `backend/factflow.db*`, `backend/uploads/`, `backend/derived/`, or `backend/venv/`
* `android/keystore.properties` or `*.jks` / `*.keystore` signing files

Always inspect `git status` before running `git add -A`.
