"""
FactFlow Live Evaluator & Multimodal Pipeline Dashboard v2.0.

Provides:
- GET /dashboard               -> Interactive, animated visual pipeline dashboard
- GET /api/v1/dashboard/stats  -> Aggregate statistics (clips, verdicts, status)
- GET /api/v1/dashboard/live   -> Telemetry for the latest clip + recent clip list
- GET /api/v1/dashboard/clip/{clip_id} -> Full multimodal artifacts for a specific clip
- GET /api/v1/dashboard/keyframe/{clip_id}/{frame_name} -> Image file response for keyframes
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import DERIVED_DIR, UPLOADS_DIR
from app.db.session import get_db
from app.models.schemas import Claim, Clip, Verdict, VerificationPackage

dashboard_router = APIRouter()


def _format_utc_iso(dt: Optional[datetime]) -> Optional[str]:
    """Ensure datetime has UTC timezone and ISO format with UTC indicator."""
    if not dt:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def _find_clip_keyframes(clip_id: str) -> List[str]:
    """Find all extracted keyframe image filenames for a clip."""
    keyframes: List[str] = []
    # Check DERIVED_DIR matching folders
    for d in DERIVED_DIR.glob(f"{clip_id}*"):
        if d.is_dir():
            for f in sorted(list(d.glob("*.jpg")) + list(d.glob("*.png")) + list(d.glob("*.jpeg"))):
                if f.name not in keyframes:
                    keyframes.append(f.name)
    # Check UPLOADS_DIR matching folders or files
    for d in UPLOADS_DIR.glob(f"{clip_id}*"):
        if d.is_dir():
            for f in sorted(list(d.glob("*.jpg")) + list(d.glob("*.png")) + list(d.glob("*.jpeg"))):
                if f.name not in keyframes:
                    keyframes.append(f.name)
    return keyframes


def _resolve_keyframe_path(clip_id: str, frame_name: str) -> Optional[Path]:
    """Safely locate a keyframe file path on disk without directory traversal."""
    safe_name = Path(frame_name).name
    if not safe_name or safe_name in {".", ".."}:
        return None

    # Check DERIVED_DIR
    for d in DERIVED_DIR.glob(f"{clip_id}*"):
        if d.is_dir():
            candidate = d / safe_name
            if candidate.is_file():
                return candidate

    # Check UPLOADS_DIR
    for d in UPLOADS_DIR.glob(f"{clip_id}*"):
        if d.is_dir():
            candidate = d / safe_name
            if candidate.is_file():
                return candidate
        elif d.is_file() and d.name == safe_name:
            return d

    return None


async def _serialize_clip_telemetry(clip: Clip, db: AsyncSession) -> Dict[str, Any]:
    """Assemble complete pipeline telemetry for a single clip."""
    claim_row = (await db.execute(select(Claim).where(Claim.clip_id == clip.clip_id))).scalars().first()
    verdict_row = (await db.execute(select(Verdict).where(Verdict.clip_id == clip.clip_id))).scalars().first()

    vp_row = None
    if claim_row:
        vp_row = (await db.execute(select(VerificationPackage).where(VerificationPackage.claim_id == claim_row.claim_id))).scalars().first()

    pkg_data = {}
    if vp_row and vp_row.package_json:
        if isinstance(vp_row.package_json, dict):
            pkg_data = vp_row.package_json
        else:
            try:
                pkg_data = json.loads(vp_row.package_json)
            except Exception:
                pkg_data = {}

    keyframes = _find_clip_keyframes(clip.clip_id)

    sources_list = []
    if verdict_row and verdict_row.sources:
        raw_s = verdict_row.sources
        if isinstance(raw_s, str):
            try:
                raw_s = json.loads(raw_s)
            except Exception:
                raw_s = []
        if isinstance(raw_s, list):
            sources_list = raw_s

    transcript_segments = []
    ocr_disk_text = ""
    speech_disk_text = ""

    for d in DERIVED_DIR.glob(f"{clip.clip_id}*"):
        if d.is_dir():
            wt_path = d / "whisper_transcript.json"
            if wt_path.is_file():
                try:
                    wt_data = json.loads(wt_path.read_text(encoding="utf-8"))
                    raw_transcription = []
                    if isinstance(wt_data, list):
                        raw_transcription = wt_data
                    elif isinstance(wt_data, dict):
                        if "transcription" in wt_data and isinstance(wt_data["transcription"], list):
                            raw_transcription = wt_data["transcription"]
                        elif "segments" in wt_data and isinstance(wt_data["segments"], list):
                            raw_transcription = wt_data["segments"]

                    speech_parts = []
                    for seg in raw_transcription:
                        if not isinstance(seg, dict):
                            continue
                        txt = seg.get("text", "").strip()
                        offsets = seg.get("offsets") or {}
                        start = seg.get("start")
                        end = seg.get("end")
                        if start is None and "from" in offsets:
                            try:
                                start = float(offsets["from"]) / 1000.0
                            except (ValueError, TypeError):
                                start = 0.0
                        if end is None and "to" in offsets:
                            try:
                                end = float(offsets["to"]) / 1000.0
                            except (ValueError, TypeError):
                                end = 0.0
                        start = start or 0.0
                        end = end or 0.0
                        if txt:
                            transcript_segments.append({
                                "start": round(start, 2),
                                "end": round(end, 2),
                                "text": txt
                            })
                            speech_parts.append(txt)
                    if speech_parts and not speech_disk_text:
                        speech_disk_text = " ".join(speech_parts)
                except Exception as wt_err:
                    logger.debug("Error parsing whisper_transcript.json: %s", wt_err)

            ocr_path = d / "ocr_segments.json"
            if ocr_path.is_file():
                try:
                    ocr_data = json.loads(ocr_path.read_text(encoding="utf-8"))
                    if isinstance(ocr_data, list):
                        seen_ocr = set()
                        ocr_lines = []
                        for item in ocr_data:
                            if isinstance(item, dict):
                                t = item.get("text", "").strip()
                                if t and t not in seen_ocr:
                                    seen_ocr.add(t)
                                    ts = item.get("frame_ts")
                                    if ts is not None:
                                        ocr_lines.append(f"[{float(ts):.2f}s] {t}")
                                    else:
                                        ocr_lines.append(t)
                        if ocr_lines and not ocr_disk_text:
                            ocr_disk_text = "\n".join(ocr_lines)
                except Exception as ocr_err:
                    logger.debug("Error parsing ocr_segments.json: %s", ocr_err)

    return {
        "clip_id": clip.clip_id,
        "status": clip.status,
        "stage": clip.stage or "unknown",
        "uploaded_at": _format_utc_iso(clip.uploaded_at),
        "duration_sec": clip.duration_sec,
        "error_message": clip.error_message,
        "keyframes": [
            {
                "filename": kf,
                "url": f"/api/v1/dashboard/keyframe/{clip.clip_id}/{kf}"
            }
            for kf in keyframes
        ],
        "preprocessing": {
            "duration_sec": clip.duration_sec,
            "keyframe_count": len(keyframes),
            "ocr_text": pkg_data.get("ocr_text") or ocr_disk_text,
            "speech_transcript": pkg_data.get("speech_transcript") or speech_disk_text,
            "whisper_segments": transcript_segments,
            "scene_summary": pkg_data.get("scene_summary", ""),
        },
        "mcie": {
            "claim_id": claim_row.claim_id if claim_row else None,
            "claim_type": claim_row.claim_type if claim_row else None,
            "verification_target": claim_row.verification_target if claim_row else (pkg_data.get("verification_target") or "General Verification Target"),
            "explicit_claims": claim_row.explicit_claims if claim_row else pkg_data.get("explicit_claims", []),
            "implied_claims": claim_row.implied_claims if claim_row else pkg_data.get("implied_claims", []),
            "mcie_confidence": claim_row.mcie_confidence if claim_row else pkg_data.get("confidence"),
            "entities": pkg_data.get("entities") or {"event": None, "location": None, "date": None},
        },
        "vpg": {
            "verification_query": vp_row.verification_query if vp_row else pkg_data.get("verification_query", ""),
            "priority_keyframes": vp_row.priority_keyframes if vp_row else pkg_data.get("priority_keyframes", []),
            "raw_package": pkg_data,
        },
        "verdict": {
            "verdict": verdict_row.verdict if verdict_row else None,
            "confidence": int(verdict_row.confidence) if (verdict_row and verdict_row.confidence is not None) else None,
            "claim_text": verdict_row.claim_text if verdict_row else None,
            "summary": verdict_row.summary if verdict_row else None,
            "short_summary": verdict_row.short_summary if verdict_row else None,
            "detailed_summary": verdict_row.detailed_summary if verdict_row else None,
            "sources": sources_list,
            "generated_at": _format_utc_iso(verdict_row.generated_at) if verdict_row else None,
        }
    }


@dashboard_router.get("/api/v1/dashboard/stats")
async def get_dashboard_stats(db: AsyncSession = Depends(get_db)):
    """Summary counts and metrics for the evaluator dashboard."""
    total_clips = (await db.execute(select(func.count()).select_from(Clip))).scalar_one()
    completed_clips = (await db.execute(select(func.count()).select_from(Clip).where(Clip.status == "completed"))).scalar_one()
    failed_clips = (await db.execute(select(func.count()).select_from(Clip).where(Clip.status == "failed"))).scalar_one()
    processing_clips = (await db.execute(select(func.count()).select_from(Clip).where(Clip.status == "processing"))).scalar_one()

    true_count = (await db.execute(select(func.count()).select_from(Verdict).where(func.upper(Verdict.verdict) == "TRUE"))).scalar_one()
    false_count = (await db.execute(select(func.count()).select_from(Verdict).where(func.upper(Verdict.verdict) == "FALSE"))).scalar_one()
    misleading_count = (await db.execute(select(func.count()).select_from(Verdict).where(func.upper(Verdict.verdict) == "MISLEADING"))).scalar_one()
    inconclusive_count = (await db.execute(select(func.count()).select_from(Verdict).where(func.upper(Verdict.verdict) == "INCONCLUSIVE"))).scalar_one()

    return {
        "total_clips": total_clips,
        "completed_clips": completed_clips,
        "failed_clips": failed_clips,
        "processing_clips": processing_clips,
        "verdicts": {
            "TRUE": true_count,
            "FALSE": false_count,
            "MISLEADING": misleading_count,
            "INCONCLUSIVE": inconclusive_count,
        }
    }


@dashboard_router.get("/api/v1/dashboard/live")
async def get_dashboard_live(db: AsyncSession = Depends(get_db)):
    """Live telemetry stream endpoint: returns the latest clip + recent 30 clips."""
    latest_clip = (await db.execute(select(Clip).order_by(Clip.uploaded_at.desc()).limit(1))).scalars().first()

    latest_telemetry = None
    if latest_clip:
        latest_telemetry = await _serialize_clip_telemetry(latest_clip, db)

    recent_clips_query = await db.execute(select(Clip).order_by(Clip.uploaded_at.desc()).limit(30))
    recent_clips = recent_clips_query.scalars().all()

    recent_list = []
    for c in recent_clips:
        v = (await db.execute(select(Verdict).where(Verdict.clip_id == c.clip_id))).scalars().first()
        kf_list = _find_clip_keyframes(c.clip_id)
        recent_list.append({
            "clip_id": c.clip_id,
            "status": c.status,
            "stage": c.stage,
            "uploaded_at": _format_utc_iso(c.uploaded_at),
            "verdict": v.verdict if v else None,
            "confidence": int(v.confidence) if (v and v.confidence is not None) else None,
            "claim_text": v.claim_text if v else None,
            "keyframes_count": len(kf_list),
        })

    return {
        "latest": latest_telemetry,
        "recent": recent_list,
    }


@dashboard_router.get("/api/v1/dashboard/clip/{clip_id}")
async def get_dashboard_clip_detail(clip_id: str, db: AsyncSession = Depends(get_db)):
    """Detailed pipeline telemetry for any specific clip."""
    clip = (await db.execute(select(Clip).where(Clip.clip_id == clip_id))).scalars().first()
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")

    telemetry = await _serialize_clip_telemetry(clip, db)
    return telemetry


@dashboard_router.get("/api/v1/dashboard/keyframe/{clip_id}/{frame_name}")
async def get_dashboard_keyframe(clip_id: str, frame_name: str):
    """Serve a keyframe image from disk."""
    file_path = _resolve_keyframe_path(clip_id, frame_name)
    if not file_path or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Keyframe image not found")

    media_type = "image/jpeg" if file_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    return FileResponse(file_path, media_type=media_type)


_FAVICON_BYTES = base64.b64decode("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")

@dashboard_router.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    return Response(content=_FAVICON_BYTES, media_type="image/png")


@dashboard_router.get("/dashboard", response_class=HTMLResponse)
async def serve_dashboard():
    """Serve the complete, standalone FactFlow Multimodal Pipeline Dashboard v2."""
    return HTMLResponse(content=_DASHBOARD_HTML)


# ─────────────────────────────────────────────────────────────────────────────
# STANDALONE ARCHITECTURAL PIPELINE CONSOLE (HTML5 + CSS3 + CANVAS PARTICLES)
# ─────────────────────────────────────────────────────────────────────────────

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <link rel="icon" type="image/png" href="data:image/png;base64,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">
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>FactFlow — Multimodal AI Pipeline Console</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Source+Serif+4:wght@500;600&display=swap" rel="stylesheet">
<style>
  :root {
    --bg-void: #0B0F19;
    --bg-surface: #121826;
    --bg-panel: rgba(18, 24, 38, 0.88);
    --bg-panel-elevated: rgba(24, 32, 50, 0.94);
    --border-subtle: rgba(255, 255, 255, 0.08);
    --border-hover: rgba(255, 255, 255, 0.18);
    --border-focus: #0A84FF;
    --accent-blue: #0A84FF;
    --accent-blue-subtle: rgba(10, 132, 255, 0.12);
    --accent-emerald: #30D158;
    --accent-amber: #FF9F0A;
    --accent-ruby: #FF453A;
    --accent-purple: #BF5AF2;
    --text-primary: #FFFFFF;
    --text-secondary: rgba(255, 255, 255, 0.72);
    --text-muted: rgba(255, 255, 255, 0.45);
    --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Inter", sans-serif;
    --font-mono: ui-monospace, "SF Mono", "Menlo", monospace;
  
    --cyan: #00F0FF;
    --cyan-glow: rgba(0, 240, 255, 0.45);
    --purple: #B388FF;
    --purple-glow: rgba(179, 136, 255, 0.45);
    --emerald: #00E676;
    --emerald-glow: rgba(0, 230, 118, 0.45);
    --amber: #FFB300;
    --amber-glow: rgba(255, 179, 0, 0.45);
    --ruby: #FF5252;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background-color: var(--bg-void);
    background-image: 
      radial-gradient(circle at 50% 0%, rgba(10, 132, 255, 0.05) 0%, transparent 50%),
      radial-gradient(rgba(255, 255, 255, 0.03) 1px, transparent 1px);
    background-size: 100% 100%, 28px 28px;
    color: var(--text-primary);
    font-family: var(--font-sans);
    min-height: 100vh;
    overflow-x: hidden;
    position: relative;
  }

  /* Custom Scrollbar */
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: rgba(0, 0, 0, 0.3); }
  ::-webkit-scrollbar-thumb { background: rgba(255, 255, 255, 0.15); border-radius: 3px; }
  ::-webkit-scrollbar-thumb:hover { background: var(--cyan); }

  /* Top Telemetry Header */
  header {
    background: rgba(6, 11, 24, 0.82);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border-bottom: 1px solid var(--border-subtle);
    padding: 12px 28px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0;
    z-index: 100;
  }

  .brand-group {
    display: flex;
    align-items: center;
    gap: 14px;
  }

  .brand-logo-mark {
    width: 32px;
    height: 32px;
    border-radius: 8px;
    background: #0A84FF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 16px;
    color: #fff;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3);
  }

  .brand-title {
    font-size: 16px;
    font-weight: 800;
    letter-spacing: -0.02em;
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .brand-badge {
    font-size: 9.5px;
    font-weight: 700;
    font-family: var(--font-mono);
    padding: 2px 7px;
    border-radius: 6px;
    background: rgba(0, 240, 255, 0.12);
    border: 1px solid rgba(0, 240, 255, 0.3);
    color: var(--cyan);
    letter-spacing: 0.06em;
  }

  .brand-sub {
    font-size: 11px;
    color: var(--text-muted);
  }

  /* Header Center Status Pill */
  .center-telemetry-pill {
    display: flex;
    align-items: center;
    gap: 16px;
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid var(--border-subtle);
    padding: 6px 16px;
    border-radius: 999px;
  }

  .pill-stat {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 11.5px;
  }

  .pill-label { color: var(--text-muted); font-size: 10.5px; }
  .pill-val { font-family: var(--font-mono); font-weight: 700; }

  .live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--emerald);
    box-shadow: 0 0 8px var(--emerald);
    animation: liveBlink 1.8s infinite;
  }

  @keyframes liveBlink {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(0.85); }
  }

  /* Header Action Controls */
  .header-actions {
    display: flex;
    align-items: center;
    gap: 10px;
  }

  .action-btn {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid var(--border-subtle);
    color: var(--text-primary);
    font-family: var(--font-sans);
    font-size: 12px;
    font-weight: 600;
    padding: 7px 13px;
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.2s ease;
    display: flex;
    align-items: center;
    gap: 6px;
  }

  .action-btn:hover {
    background: rgba(255, 255, 255, 0.1);
    border-color: rgba(255, 255, 255, 0.2);
    transform: translateY(-1px);
  }

  .action-btn.active {
    background: rgba(0, 240, 255, 0.14);
    border-color: var(--cyan);
    color: var(--cyan);
    box-shadow: 0 0 12px rgba(0, 240, 255, 0.2);
  }

  .action-btn-drawer {
    background: linear-gradient(135deg, rgba(0, 82, 255, 0.25), rgba(0, 240, 255, 0.25));
    border: 1px solid rgba(0, 240, 255, 0.4);
    color: #fff;
  }

  .action-btn-drawer:hover {
    background: linear-gradient(135deg, rgba(0, 82, 255, 0.4), rgba(0, 240, 255, 0.4));
    box-shadow: 0 0 16px rgba(0, 240, 255, 0.3);
  }

  /* Main Container */
  main {
    max-width: 1560px;
    margin: 0 auto;
    padding: 12px 24px 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }

  /* Floating Metrics Popover Menu (Apple HIG Inspector) */
  .metrics-popover {
    position: fixed;
    top: 56px;
    right: 28px;
    width: 330px;
    background: rgba(20, 26, 40, 0.95);
    backdrop-filter: blur(25px);
    -webkit-backdrop-filter: blur(25px);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 12px;
    padding: 14px 16px;
    box-shadow: 0 16px 40px rgba(0, 0, 0, 0.6);
    z-index: 1000;
    display: none;
    animation: paneIn 0.18s cubic-bezier(0.16, 1, 0.3, 1);
  }

  .metrics-popover.open {
    display: block;
  }

  .metrics-popover-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 12px;
    padding-bottom: 10px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    color: #FFFFFF;
  }

  .metrics-close-btn {
    background: transparent;
    border: none;
    color: var(--text-muted);
    font-size: 14px;
    cursor: pointer;
    padding: 2px 6px;
    border-radius: 4px;
  }

  .metrics-close-btn:hover {
    color: #fff;
    background: rgba(255, 255, 255, 0.1);
  }

  .metrics-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .metric-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 10px;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.04);
  }

  .metric-row-label {
    font-size: 12px;
    font-weight: 500;
    color: rgba(255, 255, 255, 0.7);
  }

  .metric-row-val {
    font-size: 13.5px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    color: #FFFFFF;
  }

  .metric-row-val.val-true { color: #30D158; }
  .metric-row-val.val-misleading { color: #FF9F0A; }
  .metric-row-val.val-false { color: #FF453A; }
  .metric-row-val.val-status { color: #0A84FF; }

  .metric-row-status {
    margin-top: 4px;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    padding-top: 10px;
  }

  .pipeline-showcase {
    position: relative;
    width: 100%;
    margin: 0;
    padding: 0;
  }

  /* The Circuit Arena - Generous height utilizing vertical space, shifted up to fill screen */
  .circuit-arena {
    position: relative;
    width: 100%;
    height: 460px;
    border-radius: 14px;
    background-color: #0A0E17;
    background-image: radial-gradient(circle, rgba(255, 255, 255, 0.06) 1px, transparent 1px);
    background-size: 24px 24px;
    border: 1px solid var(--border-subtle);
    box-shadow: 0 16px 40px rgba(0, 0, 0, 0.45);
    overflow: hidden;
  }

  #packetCanvas {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 1;
  }

  /* Interactive Stage Nodes in Arena */
  .nodes-layer {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    z-index: 2;
    pointer-events: none;
  }

  .stage-node-box {
    position: absolute;
    pointer-events: auto;
    width: 260px;
    transform: translate(-50%, -50%);
    background: rgba(18, 24, 38, 0.94);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 12px;
    padding: 12px 14px;
    cursor: pointer;
    transition: width 0.25s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.2s ease, border-color 0.2s ease;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    z-index: 2;
  }

  .stage-node-box:hover {
    border-color: rgba(255, 255, 255, 0.25);
    background: rgba(24, 32, 50, 0.98);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.6), inset 0 1px 0 rgba(255, 255, 255, 0.1);
    z-index: 15;
  }

  .stage-node-box.expanded {
    width: 274px;
    z-index: 25;
  }

  .node-box-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 6px;
  }

  .node-step-tag {
    font-size: 11px;
    font-weight: 600;
    color: rgba(255, 255, 255, 0.55);
    letter-spacing: -0.01em;
  }

  .node-status-badge {
    font-size: 11px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 5px;
    background: rgba(255, 255, 255, 0.08);
    color: rgba(255, 255, 255, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.08);
    font-variant-numeric: tabular-nums;
  }

  .stage-node-box.completed .node-status-badge {
    background: rgba(48, 209, 88, 0.12);
    color: #30D158;
    border-color: rgba(48, 209, 88, 0.25);
  }

  .stage-node-box.active .node-status-badge {
    background: rgba(10, 132, 255, 0.15);
    color: #58A6FF;
    border-color: rgba(10, 132, 255, 0.3);
  }

  .stage-node-box.queued .node-status-badge {
    background: rgba(255, 255, 255, 0.04);
    color: rgba(255, 255, 255, 0.45);
    border-color: transparent;
  }

  .node-title {
    font-size: 13.5px;
    font-weight: 600;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    gap: 7px;
    margin-bottom: 4px;
    letter-spacing: -0.01em;
  }

  .node-icon {
    width: 15px;
    height: 15px;
    stroke: rgba(255, 255, 255, 0.65);
    flex-shrink: 0;
  }

  .stage-node-box.active .node-icon {
    stroke: #58A6FF;
  }

  .node-subtext {
    font-size: 11.5px;
    font-weight: 400;
    color: rgba(255, 255, 255, 0.68);
    line-height: 1.4;
    white-space: normal;
    overflow: visible;
    text-overflow: clip;
  }

  .node-expanded-panel {
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    display: none;
  }

  .stage-node-box.expanded .node-expanded-panel {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .expanded-bullet {
    display: flex;
    align-items: flex-start;
    gap: 6px;
    font-size: 11px;
    color: rgba(255, 255, 255, 0.7);
    line-height: 1.35;
  }

  .bullet-dot {
    color: rgba(255, 255, 255, 0.35);
    font-size: 12px;
    line-height: 1;
    margin-top: 2px;
  }

  .expanded-bullet strong {
    color: #FFFFFF;
    font-weight: 600;
  }

    /* ─────────────────────────────────────────────────────────────────────────────
     CARDIAC HEARTBEAT ANIMATION & STAGE SELECTION LOGIC
     ───────────────────────────────────────────────────────────────────────────── */

  /* 1. When actively PROCESSING: ONLY the current stage card has heartbeat */
  .stage-node-box.active {
    border-color: var(--node-color, var(--cyan)) !important;
    background: linear-gradient(145deg, rgba(16, 28, 56, 0.98), rgba(24, 38, 76, 0.98)) !important;
    animation: cardiacHeartbeat 1.5s infinite ease-in-out !important;
    z-index: 30 !important;
  }

  .stage-node-box.active::before {
    content: '';
    position: absolute;
    inset: -4px;
    border-radius: 14px;
    border: 1.5px solid var(--node-color, var(--cyan));
    pointer-events: none;
    animation: cardiacAura 1.5s infinite cubic-bezier(0.16, 1, 0.3, 1);
  }

  /* 2. When NOT processing (idle / completed): manual click/selected card gets heartbeat */
  body:not(.is-processing) .stage-node-box.selected {
    border-color: var(--node-color, var(--cyan)) !important;
    background: rgba(20, 32, 64, 0.96);
    box-shadow: 0 0 20px var(--node-glow, var(--cyan-glow));
    animation: cardiacHeartbeat 2.2s infinite ease-in-out;
    z-index: 20;
  }

  body:not(.is-processing) .stage-node-box.selected::before {
    content: '';
    position: absolute;
    inset: -4px;
    border-radius: 14px;
    border: 1.5px solid var(--node-color, var(--cyan));
    pointer-events: none;
    animation: cardiacAura 2.2s infinite cubic-bezier(0.16, 1, 0.3, 1);
  }

  /* 3. STRICT RULE: During processing, clicking other stages NEVER has heartbeat! */
  body.is-processing .stage-node-box.selected:not(.active) {
    animation: none !important;
    border-color: rgba(255, 255, 255, 0.35) !important;
    box-shadow: 0 0 12px rgba(255, 255, 255, 0.12) !important;
  }

  body.is-processing .stage-node-box.selected:not(.active)::before,
  body.is-processing .stage-node-box.selected:not(.active)::after {
    display: none !important;
    animation: none !important;
  }

  /* Double-Thump Cardiac Heartbeat Rhythm */
  @keyframes cardiacHeartbeat {
    0% {
      transform: translate(-50%, -50%) scale(1);
      box-shadow: 0 0 12px 1px var(--node-glow, rgba(0, 240, 255, 0.45));
    }
    14% {
      transform: translate(-50%, -50%) scale(1.035);
      box-shadow: 0 0 28px 6px var(--node-glow, rgba(0, 240, 255, 0.8)), inset 0 0 12px rgba(255, 255, 255, 0.2);
    }
    28% {
      transform: translate(-50%, -50%) scale(1.01);
      box-shadow: 0 0 16px 2px var(--node-glow, rgba(0, 240, 255, 0.45));
    }
    42% {
      transform: translate(-50%, -50%) scale(1.045);
      box-shadow: 0 0 36px 8px var(--node-glow, rgba(0, 240, 255, 0.95)), inset 0 0 16px rgba(255, 255, 255, 0.25);
    }
    70% {
      transform: translate(-50%, -50%) scale(1);
      box-shadow: 0 0 16px 3px var(--node-glow, rgba(0, 240, 255, 0.45));
    }
    100% {
      transform: translate(-50%, -50%) scale(1);
      box-shadow: 0 0 12px 1px var(--node-glow, rgba(0, 240, 255, 0.45));
    }
  }

  /* Expanding Cardiac Aura Shockwave Ring */
  @keyframes cardiacAura {
    0% {
      transform: scale(0.98);
      opacity: 0.85;
    }
    50% {
      opacity: 0.4;
    }
    100% {
      transform: scale(1.18);
      opacity: 0;
    }
  }

  .heartbeat-dot {
    display: inline-block;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--node-color, #00F0FF);
    margin-right: 5px;
    box-shadow: 0 0 8px var(--node-color, #00F0FF);
    animation: heartbeatPulse 1.2s infinite ease-in-out;
  }

  @keyframes heartbeatPulse {
    0%, 100% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.4); opacity: 0.6; }
  }

  .inspector-card {
    background: var(--bg-panel);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 16px 20px;
  }

  .inspector-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid var(--border-subtle);
    padding-bottom: 10px;
    margin-bottom: 14px;
  }

  .inspector-nav {
    display: flex;
    align-items: center;
    gap: 6px;
    overflow-x: auto;
  }

  .inspector-tab {
    background: transparent;
    border: 1px solid transparent;
    color: var(--text-secondary);
    font-family: var(--font-sans);
    font-size: 11.5px;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 6px;
    cursor: pointer;
    transition: all 0.2s ease;
    display: flex;
    align-items: center;
    gap: 5px;
    white-space: nowrap;
  }

  .inspector-tab:hover {
    color: #fff;
    background: rgba(255, 255, 255, 0.05);
  }

  .inspector-tab.active {
    color: var(--cyan);
    background: rgba(0, 240, 255, 0.12);
    border-color: rgba(0, 240, 255, 0.35);
  }

  .inspector-pane {
    display: none;
    animation: paneIn 0.25s ease forwards;
  }

  .inspector-pane.active {
    display: block;
  }

  @keyframes paneIn {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0); }
  }

  /* Filmstrip Gallery */
  .keyframe-filmstrip {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
    gap: 12px;
    margin-top: 10px;
  }

  .filmstrip-card {
    background: rgba(10, 16, 32, 0.8);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    overflow: hidden;
    cursor: pointer;
    transition: all 0.2s ease;
  }

  .filmstrip-card:hover {
    transform: scale(1.02);
    border-color: var(--cyan);
    box-shadow: 0 0 16px rgba(0, 240, 255, 0.2);
  }

  .filmstrip-img {
    width: 100%;
    height: 110px;
    object-fit: cover;
    background: #000;
    display: block;
  }

  .filmstrip-meta {
    padding: 6px 10px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 10px;
    font-family: var(--font-mono);
    color: var(--text-muted);
  }

  /* Code / JSON Box */
  .code-display {
    background: rgba(5, 9, 18, 0.85);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 12px 14px;
    font-family: var(--font-mono);
    font-size: 11.5px;
    line-height: 1.55;
    color: #CBD5E1;
    overflow-x: auto;
    max-height: 250px;
  }

  /* Verdict Display */
  .verdict-hero {
    display: flex;
    gap: 16px;
    align-items: stretch;
  }

  .verdict-summary-side {
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .verdict-badge-lg {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12.5px;
    font-weight: 800;
    font-family: var(--font-mono);
    padding: 4px 12px;
    border-radius: 999px;
    letter-spacing: 0.05em;
    width: fit-content;
  }

  .v-true { background: rgba(0, 230, 118, 0.15); color: var(--emerald); border: 1px solid rgba(0, 230, 118, 0.4); }
  .v-false { background: rgba(255, 82, 82, 0.15); color: var(--ruby); border: 1px solid rgba(255, 82, 82, 0.4); }
  .v-misleading { background: rgba(255, 179, 0, 0.15); color: var(--amber); border: 1px solid rgba(255, 179, 0, 0.4); }
  .v-inconclusive { background: rgba(148, 163, 184, 0.15); color: var(--text-muted); border: 1px solid rgba(148, 163, 184, 0.3); }

  .summary-card {
    background: rgba(15, 23, 42, 0.6);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 8px 12px;
  }

  .summary-card-label {
    font-size: 9.5px;
    font-weight: 700;
    text-transform: uppercase;
    color: var(--cyan);
    margin-bottom: 3px;
  }

  /* ─────────────────────────────────────────────────────────────────────────────
     SLIDE-OUT RECORDINGS & HISTORY DRAWER
     ───────────────────────────────────────────────────────────────────────────── */
  .drawer-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(0, 0, 0, 0.65);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.3s cubic-bezier(0.16, 1, 0.3, 1);
    z-index: 998;
  }

  .drawer-backdrop.open {
    opacity: 1;
    pointer-events: auto;
  }

  .history-drawer {
    position: fixed;
    top: 0;
    right: 0;
    width: 440px;
    max-width: 92vw;
    height: 100vh;
    background: rgba(8, 14, 28, 0.94);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border-left: 1px solid var(--border-subtle);
    box-shadow: -10px 0 40px rgba(0, 0, 0, 0.7);
    z-index: 999;
    transform: translateX(100%);
    transition: transform 0.35s cubic-bezier(0.16, 1, 0.3, 1);
    display: flex;
    flex-direction: column;
  }

  .history-drawer.open {
    transform: translateX(0);
  }

  .drawer-header {
    padding: 20px 22px;
    border-bottom: 1px solid var(--border-subtle);
    display: flex;
    align-items: center;
    justify-content: space-between;
  }

  .drawer-title-group {
    display: flex;
    align-items: center;
    gap: 10px;
  }

  .drawer-close-btn {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid var(--border-subtle);
    color: var(--text-secondary);
    font-size: 16px;
    width: 32px;
    height: 32px;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    transition: all 0.2s;
  }

  .drawer-close-btn:hover {
    background: rgba(255, 255, 255, 0.12);
    color: #fff;
  }

  .drawer-search-bar {
    padding: 14px 22px 10px;
  }

  .drawer-search-input {
    width: 100%;
    background: rgba(15, 23, 42, 0.7);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 10px 14px;
    color: #fff;
    font-family: var(--font-sans);
    font-size: 13px;
    outline: none;
    transition: border 0.2s;
  }

  .drawer-search-input:focus {
    border-color: var(--cyan);
    box-shadow: 0 0 10px rgba(0, 240, 255, 0.2);
  }

  .drawer-filter-chips {
    display: flex;
    gap: 6px;
    padding: 0 22px 12px;
    overflow-x: auto;
  }

  .filter-chip {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid var(--border-subtle);
    color: var(--text-muted);
    font-size: 11px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 6px;
    cursor: pointer;
    white-space: nowrap;
  }

  .filter-chip.active {
    background: rgba(0, 240, 255, 0.12);
    border-color: var(--cyan);
    color: var(--cyan);
  }

  .drawer-list {
    flex: 1;
    overflow-y: auto;
    padding: 10px 22px 24px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  .drawer-item {
    background: rgba(15, 23, 42, 0.6);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 12px 14px;
    cursor: pointer;
    transition: all 0.2s ease;
  }

  .drawer-item:hover {
    border-color: rgba(0, 240, 255, 0.35);
    background: rgba(20, 32, 60, 0.7);
    transform: translateX(-2px);
  }

  .drawer-item.selected {
    border-color: var(--cyan);
    background: rgba(0, 240, 255, 0.08);
  }

  .drawer-item-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 6px;
  }

  .drawer-item-claim {
    font-size: 12.5px;
    color: var(--text-primary);
    line-height: 1.4;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }

  /* Lightbox Modal */
  .modal-overlay {
    position: fixed;
    inset: 0;
    background: rgba(0, 0, 0, 0.85);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    display: none;
    align-items: center;
    justify-content: center;
    z-index: 10000;
    padding: 24px;
  }

  .modal-overlay.open { display: flex; }
  .modal-content { max-width: 90vw; max-height: 90vh; }
  .modal-img { max-width: 100%; max-height: 85vh; border-radius: 12px; border: 1px solid rgba(255,255,255,0.2); }

  /* Accessibility Reduced Motion (Apple HIG motion.md & accessibility.md) */
  @media (prefers-reduced-motion: reduce) {
    .stage-node-box.active,
    .stage-node-box.selected,
    .brand-logo-mark::after,
    .heartbeat-dot,
    .live-dot {
      animation: none !important;
    }
    .stage-node-box.active::before,
    .stage-node-box.active::after,
    .stage-node-box.selected::before {
      display: none !important;
    }
  }

  /* ══════════ FactFlow Glass UI theme (matches the mobile app) ══════════ */
  :root {
    --bg-void:#0A1020; --bg-panel:rgba(255,255,255,0.05); --bg-panel-elevated:rgba(255,255,255,0.08);
    --border-subtle:rgba(255,255,255,0.10); --border-hover:rgba(255,255,255,0.22);
    --accent-blue:#9DB8FF; --accent-emerald:#6CC49A; --accent-amber:#E8944A; --accent-ruby:#E5675F; --accent-purple:#F0859A;
    --text-primary:#F2F5FA; --text-secondary:#B4BFD0; --text-muted:#8A97AB;
    --font-sans:"Inter",system-ui,-apple-system,"Segoe UI",sans-serif;
    --font-serif:"Source Serif 4",Georgia,serif;
    --cyan:#6CC49A; --cyan-glow:rgba(108,196,154,0.40);
    --purple:#F0859A; --purple-glow:rgba(240,133,154,0.38);
    --emerald:#8FDCB8; --emerald-glow:rgba(143,220,184,0.38);
    --amber:#E1E76B; --amber-glow:rgba(225,231,107,0.34); --ruby:#E5675F;
    --glass:linear-gradient(180deg,rgba(255,255,255,0.11),rgba(255,255,255,0.04)),rgba(9,14,28,0.35);
    --glass-edge:inset 0 0 0 1px rgba(255,255,255,0.18);
  }
  body { background-color:#0A1020; background-image:none; }
  body::before { content:""; position:fixed; inset:0; z-index:-1; pointer-events:none;
    background:
      radial-gradient(60% 55% at 0% 0%, rgba(50,200,115,0.40), transparent 70%),
      radial-gradient(50% 50% at 100% 45%, rgba(225,235,70,0.24), transparent 70%),
      radial-gradient(65% 55% at 100% 100%, rgba(235,70,105,0.40), transparent 70%); }
  header { margin:14px 24px 0; top:12px; border:0; border-radius:26px; padding:12px 18px;
    background:var(--glass); box-shadow:var(--glass-edge); }
  .brand-logo-mark { width:42px; height:42px; border-radius:13px; background:#E9EEFF; color:#0B1226;
    font-family:var(--font-serif); font-size:21px; font-weight:600; box-shadow:none; }
  .brand-title { font-family:var(--font-serif); font-weight:500; font-size:22px; letter-spacing:-0.01em; }
  .brand-badge { display:none; }
  .brand-sub { color:var(--text-secondary); }
  .center-telemetry-pill { background:rgba(255,255,255,0.05); border:1px solid rgba(255,255,255,0.10); height:42px; padding:0 16px; }
  .action-btn { height:42px; padding:0 16px; border-radius:14px; font-size:13px;
    background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.13); }
  .action-btn:hover { background:rgba(255,255,255,0.10); border-color:rgba(255,255,255,0.24); }
  .action-btn.active { background:rgba(108,196,154,0.16); border-color:rgba(108,196,154,0.5); color:#BFF0D8; box-shadow:none; }
  .action-btn-drawer, .action-btn-drawer:hover { background:rgba(150,185,255,0.18); border-color:rgba(150,185,255,0.5); color:#fff; }
  .metrics-popover, .history-drawer { background:var(--glass), #0A1020; box-shadow:var(--glass-edge), 0 30px 60px rgba(0,0,0,0.5); border-radius:22px; }
  .history-drawer { border-radius:26px 0 0 26px; border:0; }
  .circuit-arena { border-radius:26px; border:0; background:var(--glass); box-shadow:var(--glass-edge), 0 24px 50px rgba(0,0,0,0.35); }
  .stage-node-box { border-radius:20px; background:rgba(255,255,255,0.07); border:1px solid rgba(255,255,255,0.12); box-shadow:0 14px 30px rgba(0,0,0,0.30); }
  .stage-node-box:hover { border-color:rgba(255,255,255,0.28); }
  .stage-node-box.active { background:rgba(255,255,255,0.10) !important; }
  body:not(.is-processing) .stage-node-box.selected { background:rgba(255,255,255,0.09) !important;
    border-color:rgba(108,196,154,0.65) !important; box-shadow:0 0 0 1px rgba(108,196,154,0.3), 0 0 34px rgba(108,196,154,0.22), 0 14px 30px rgba(0,0,0,0.3); }
  .node-step-tag { letter-spacing:0.08em; text-transform:uppercase; font-size:10.5px; font-weight:600; color:var(--text-muted); }
  .node-title { font-family:var(--font-serif); font-weight:500; font-size:17px; }
  .node-subtext, .expanded-bullet { color:var(--text-secondary); }
  .node-status-badge { border-radius:99px; padding:2px 9px; background:rgba(108,196,154,0.16); color:#7FD1A8; border:1px solid rgba(108,196,154,0.28); }
  .inspector-card { border:0; border-radius:26px; padding:18px 22px; background:var(--glass); box-shadow:var(--glass-edge), 0 24px 50px rgba(0,0,0,0.3); }
  .inspector-tab { border-radius:99px; padding:7px 14px; font-size:13px; font-weight:500; background:rgba(255,255,255,0.05); border:1px solid rgba(255,255,255,0.12); color:var(--text-secondary); }
  .inspector-tab:hover { color:#fff; border-color:rgba(255,255,255,0.28); }
  .inspector-tab.active { background:rgba(150,185,255,0.18); border-color:rgba(150,185,255,0.5); color:#fff; }
  .summary-card { border-radius:18px; padding:14px 18px; background:rgba(255,255,255,0.05); border:1px solid rgba(255,255,255,0.09); }
  .summary-card-label { letter-spacing:0.08em; font-weight:600; color:var(--text-muted) !important; }
  .summary-card > div:not(.summary-card-label) { font-family:var(--font-serif) !important; font-size:22px !important; font-weight:500 !important; margin-top:4px; }
  .code-display { border-radius:16px; background:rgba(0,0,0,0.28); border:1px solid rgba(255,255,255,0.07); color:var(--text-secondary); }
  .filmstrip-card, .drawer-item, .modal-content { border-radius:18px; background:rgba(255,255,255,0.05); border:1px solid rgba(255,255,255,0.09); }
  .drawer-item:hover, .drawer-item.selected { border-color:rgba(150,185,255,0.5); background:rgba(150,185,255,0.10); }
  .filter-chip { border-radius:99px; padding:5px 12px; background:rgba(255,255,255,0.05); border:1px solid rgba(255,255,255,0.12); }
  .filter-chip.active { background:rgba(150,185,255,0.18); border-color:rgba(150,185,255,0.5); color:#fff; }
  .drawer-search-input { border-radius:14px; background:rgba(255,255,255,0.05); border:1px solid rgba(255,255,255,0.14); }
  ::-webkit-scrollbar-thumb:hover { background:var(--cyan); }

  /* ══════════ Pipeline animation layer ══════════ */
  .stage-node-box { width:236px; transition:width .5s cubic-bezier(.16,1,.3,1), box-shadow .9s ease, border-color .9s ease, opacity .9s ease, filter .9s ease; }
  .stage-node-box.expanded { width:252px; }
  .stage-node-box.queued { opacity:.5; filter:saturate(.7); }
  .stage-node-box.queued:hover, .stage-node-box.queued.selected { opacity:.9; }
  .stage-node-box.completed .node-status-badge { background:rgba(108,196,154,0.16); color:#7FD1A8; border-color:rgba(108,196,154,0.3); }
  .stage-node-box.queued .node-status-badge { background:rgba(255,255,255,0.05); color:var(--text-muted); border-color:rgba(255,255,255,0.08); }
  .stage-node-box.active .node-status-badge { background:rgba(225,231,107,0.16); color:#E8EC8A; border-color:rgba(225,231,107,0.4); }
  .stage-node-box.active { animation:ffIgnite 1.8s cubic-bezier(.2,.7,.2,1) 1, ffActive 5s ease-in-out 1.8s infinite !important; border-color:var(--node-color, var(--cyan)) !important; }
  .stage-node-box.active::before { display:block !important; content:''; position:absolute; inset:-5px; border-radius:25px;
    border:1.5px solid var(--node-color, var(--cyan)); pointer-events:none; animation:ffAura 5s ease-out infinite !important; }
  .stage-node-box.active .heartbeat-dot { animation:heartbeatPulse 2.6s infinite ease-in-out !important; }
  .stage-node-box.completed { animation:ffSettle 2s ease-out 1; }
  .stage-node-box.recv { animation:recvFlash 1s ease-out 1 !important; }
  @keyframes ffActive { 0%,100% { box-shadow:0 0 14px 0 var(--node-glow), 0 14px 30px rgba(0,0,0,.3); }
    50% { box-shadow:0 0 34px 2px var(--node-glow), 0 14px 30px rgba(0,0,0,.3); } }
  @keyframes ffIgnite { 0% { box-shadow:0 0 0 0 var(--node-glow), 0 14px 30px rgba(0,0,0,.3); filter:brightness(1); }
    35% { box-shadow:0 0 0 9px var(--node-glow), 0 0 50px var(--node-glow), 0 14px 30px rgba(0,0,0,.3); filter:brightness(1.22); }
    100% { box-shadow:0 0 14px 0 var(--node-glow), 0 14px 30px rgba(0,0,0,.3); filter:brightness(1); } }
  @keyframes ffSettle { 0% { box-shadow:0 0 30px 2px var(--node-glow), 0 14px 30px rgba(0,0,0,.3); }
    100% { box-shadow:0 0 0 0 transparent, 0 14px 30px rgba(0,0,0,.3); } }
  @keyframes ffAura { 0% { opacity:0; transform:scale(1); } 18% { opacity:.65; } 100% { opacity:0; transform:scale(1.14); } }
  @keyframes recvFlash { 0% { box-shadow:0 0 0 0 transparent; } 30% { box-shadow:0 0 26px 2px var(--node-glow); }
    100% { box-shadow:0 0 0 0 transparent, 0 14px 30px rgba(0,0,0,.3); } }
  @media (prefers-reduced-motion: reduce) { .stage-node-box.active, .stage-node-box.recv, .stage-node-box.active::before { animation:none !important; } }

  .brand-logo-mark {
    width: 52px;
    height: 52px;
    border-radius: 14px;
    overflow: hidden;
    background: #000;
    display: flex;
    align-items: center;
    justify-content: center;
    border: 1px solid rgba(255, 255, 255, 0.15);
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.5), 0 0 16px rgba(52, 211, 153, 0.18);
    flex-shrink: 0;
  }
  .brand-logo-img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }

</style>
</head>
<body>

<header>
  <div class="brand-group">
    <div class="brand-logo-mark"><img src="data:image/png;base64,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" alt="FactFlow Logo" class="brand-logo-img" /></div>
    <div>
      <div class="brand-title">
        FactFlow <span class="brand-badge">MCIE Architectural Pipeline</span>
      </div>
      <div class="brand-sub">Real-Time Multimodal Video Verification Engine</div>
    </div>
  </div>

  <div class="center-telemetry-pill">
    <div class="live-dot"></div>
    <div class="pill-stat">
      <span class="pill-label">Status:</span>
      <span class="pill-val" id="telemetryStatus" style="color: var(--accent-emerald);">Live Monitoring</span>
    </div>
    <div class="pill-stat">
      <span class="pill-label">Active Clip:</span>
      <span class="pill-val" id="telemetryClipId" style="color: var(--accent-blue);">--</span>
    </div>
  </div>

  <div class="header-actions">
    <button class="action-btn" id="btnMetrics" onclick="toggleMetricsMenu(event)" aria-label="Toggle pipeline metrics overview">
      <svg class="btn-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 20V10M12 20V4M6 20v-6"/></svg>
      <span>Metrics</span>
    </button>
    <button class="action-btn" id="btnDemoRun" onclick="runPipelineDemoSequence()" aria-label="Run automated stage-by-stage demo sequence">
      <svg class="btn-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg>
      <span>Demo Run</span>
    </button>
    <button class="action-btn active" id="btnFlowToggle" onclick="toggleFlowAnimation()" aria-label="Toggle pipeline animation flow">
      <svg class="btn-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>
      <span id="flowBtnLabel">Flow: Active</span>
    </button>
    <button class="action-btn active" id="btnAutoSync" onclick="toggleAutoSync()" aria-label="Toggle live clip auto-sync">
      <svg class="btn-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21.5 2v6h-6M21.34 15.57a10 10 0 1 1-.57-8.38l5.67-5.67"/></svg>
      <span id="autoSyncLabel">Auto-Sync</span>
    </button>
    <button class="action-btn action-btn-drawer" onclick="openDrawer()" aria-label="Open clip history and archives drawer">
      <svg class="btn-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>
      <span>History (<span id="drawerCount">0</span>)</span>
    </button>
  </div>
</header>

<!-- Floating Metrics Popover Menu (Hidden from main screen flow to preserve single-screen view) -->
<!-- Floating Metrics Popover Menu (Apple HIG Inspector) -->
<div class="metrics-popover" id="metricsMenu" onclick="event.stopPropagation()">
  <div class="metrics-popover-header">
    <div style="display: flex; align-items: center; gap: 8px;">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 20V10M12 20V4M6 20v-6"/></svg>
      <span style="font-weight: 600; font-size: 13px;">Pipeline Verification Metrics</span>
    </div>
    <button class="metrics-close-btn" onclick="toggleMetricsMenu(event)" aria-label="Close metrics menu">✕</button>
  </div>
  <div class="metrics-list">
    <div class="metric-row">
      <span class="metric-row-label">Total Processed Clips</span>
      <span class="metric-row-val" id="mTotalClips">--</span>
    </div>
    <div class="metric-row">
      <span class="metric-row-label">True Assertions</span>
      <span class="metric-row-val val-true" id="mTrueCount">--</span>
    </div>
    <div class="metric-row">
      <span class="metric-row-label">Misleading Claims</span>
      <span class="metric-row-val val-misleading" id="mMisleadingCount">--</span>
    </div>
    <div class="metric-row">
      <span class="metric-row-label">False / Fabricated</span>
      <span class="metric-row-val val-false" id="mFalseCount">--</span>
    </div>
    <div class="metric-row metric-row-status">
      <span class="metric-row-label">Pipeline Status</span>
      <span class="metric-row-val val-status" id="mCurrentStage">IDLE</span>
    </div>
  </div>
</div>

<main>

  <!-- Centerpiece: High-Tech Dataflow Pipeline & Traveling Media Packets -->
  <section class="pipeline-showcase" aria-label="MCIE ARCHITECTURAL Multimodal Pipeline Flow">

<!-- The Circuit Arena with Canvas Packets and Nodes -->
    <div class="circuit-arena" id="circuitArena">
      <canvas id="packetCanvas"></canvas>

      <div class="nodes-layer">
        <!-- Node 1: Ingestion -->
        <div class="stage-node-box" id="node-01" style="left: 10%; top: 50%; --node-color: var(--cyan); --node-glow: var(--cyan-glow);" onclick="selectStage(1)">
          <div class="node-box-top">
            <span class="node-step-tag">Stage 1</span>
            <span class="node-status-badge" id="badge-01">Demuxed</span>
          </div>
          <div class="node-title">
            <svg class="node-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
            Video Demuxing
          </div>
          <div class="node-subtext">Extracts frame buffer and 16 kHz audio</div>
          <div class="node-expanded-panel">
            <div class="expanded-bullet"><span class="bullet-dot">•</span> <span><strong>FFmpeg Demux:</strong> Splits MP4 into frames & audio</span></div>
            <div class="expanded-bullet"><span class="bullet-dot">•</span> <span><strong>Stream Buffer:</strong> Circular memory buffer for low-latency ingest</span></div>
          </div>
        </div>

        <!-- Node 2: Vision & PaddleOCR -->
        <div class="stage-node-box" id="node-02" style="left: 29%; top: 28%; --node-color: var(--cyan); --node-glow: var(--cyan-glow);" onclick="selectStage(2)">
          <div class="node-box-top">
            <span class="node-step-tag">Stage 2 · Vision</span>
            <span class="node-status-badge" id="badge-02">4 Frames</span>
          </div>
          <div class="node-title">
            <svg class="node-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>
            Vision & OCR
          </div>
          <div class="node-subtext">Keyframe selection and on-screen OCR text</div>
          <div class="node-expanded-panel">
            <div class="expanded-bullet"><span class="bullet-dot">•</span> <span><strong>OpenCV Motion:</strong> Discards redundant duplicate frames</span></div>
            <div class="expanded-bullet"><span class="bullet-dot">•</span> <span><strong>PaddleOCR:</strong> Extracts on-screen text overlays with confidence</span></div>
          </div>
        </div>

        <!-- Node 3: Whisper Speech ASR -->
        <div class="stage-node-box" id="node-03" style="left: 29%; top: 72%; --node-color: var(--amber); --node-glow: var(--amber-glow);" onclick="selectStage(3)">
          <div class="node-box-top">
            <span class="node-step-tag">Stage 3 · Audio</span>
            <span class="node-status-badge" id="badge-03">Whisper ASR</span>
          </div>
          <div class="node-title">
            <svg class="node-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/></svg>
            Speech Transcription
          </div>
          <div class="node-subtext">Faster-Whisper speech-to-text with timestamps</div>
          <div class="node-expanded-panel">
            <div class="expanded-bullet"><span class="bullet-dot">•</span> <span><strong>Faster-Whisper:</strong> Acoustic transformer speech recognition</span></div>
            <div class="expanded-bullet"><span class="bullet-dot">•</span> <span><strong>Timestamps:</strong> Millisecond word alignment for temporal matching</span></div>
          </div>
        </div>

        <!-- Node 4: MCIE Fusion Core -->
        <div class="stage-node-box selected" id="node-04" style="left: 50%; top: 50%; --node-color: var(--purple); --node-glow: var(--purple-glow);" onclick="selectStage(4)">
          <div class="node-box-top">
            <span class="node-step-tag">Stage 4 · Fusion</span>
            <span class="node-status-badge" id="badge-04">Aligned</span>
          </div>
          <div class="node-title">
            <svg class="node-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>
            Claim Alignment
          </div>
          <div class="node-subtext">Aligns spoken audio timeline with OCR text</div>
          <div class="node-expanded-panel">
            <div class="expanded-bullet"><span class="bullet-dot">•</span> <span><strong>Timeline Sync:</strong> Cross-checks OCR text against spoken audio</span></div>
            <div class="expanded-bullet"><span class="bullet-dot">•</span> <span><strong>Claim Synthesis:</strong> Identifies core checkable factual assertions</span></div>
          </div>
        </div>

        <!-- Node 5: VPG Synthesis -->
        <div class="stage-node-box" id="node-05" style="left: 71%; top: 50%; --node-color: var(--cyan); --node-glow: var(--cyan-glow);" onclick="selectStage(5)">
          <div class="node-box-top">
            <span class="node-step-tag">Stage 5 · Package</span>
            <span class="node-status-badge" id="badge-05">VPG Ready</span>
          </div>
          <div class="node-title">
            <svg class="node-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/></svg>
            Verification Package
          </div>
          <div class="node-subtext">Assembles keyframe evidence & search query</div>
          <div class="node-expanded-panel">
            <div class="expanded-bullet"><span class="bullet-dot">•</span> <span><strong>Visual Proof:</strong> Selects priority evidence keyframes</span></div>
            <div class="expanded-bullet"><span class="bullet-dot">•</span> <span><strong>Query Compiler:</strong> Compiles targeted search verification queries</span></div>
          </div>
        </div>

        <!-- Node 6: Truth Arbiter -->
        <div class="stage-node-box" id="node-06" style="left: 90%; top: 50%; --node-color: var(--emerald); --node-glow: var(--emerald-glow);" onclick="selectStage(6)">
          <div class="node-box-top">
            <span class="node-step-tag">Stage 6 · Verdict</span>
            <span class="node-status-badge" id="badge-06">Verified</span>
          </div>
          <div class="node-title">
            <svg class="node-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/></svg>
            Truth Arbiter
          </div>
          <div class="node-subtext">Live search grounding & factual consensus</div>
          <div class="node-expanded-panel">
            <div class="expanded-bullet"><span class="bullet-dot">•</span> <span><strong>Web Grounding:</strong> Searches authoritative live sources in real time</span></div>
            <div class="expanded-bullet"><span class="bullet-dot">•</span> <span><strong>Truth Arbiter:</strong> Decides True, False, or Misleading with citations</span></div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- Deep-Dive Multimodal Artifact Inspector -->
  <section class="inspector-card">
    <div class="inspector-header">
      <div class="inspector-nav">
        <button class="inspector-tab" id="tab-btn-1" onclick="selectStage(1)">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
          <span>01. Ingestion</span>
        </button>
        <button class="inspector-tab" id="tab-btn-2" onclick="selectStage(2)">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>
          <span>02. Vision & OCR</span>
        </button>
        <button class="inspector-tab" id="tab-btn-3" onclick="selectStage(3)">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/></svg>
          <span>03. Whisper Speech</span>
        </button>
        <button class="inspector-tab active" id="tab-btn-4" onclick="selectStage(4)">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>
          <span>04. Claim Fusion</span>
        </button>
        <button class="inspector-tab" id="tab-btn-5" onclick="selectStage(5)">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/></svg>
          <span>05. Verification Package</span>
        </button>
        <button class="inspector-tab" id="tab-btn-6" onclick="selectStage(6)">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/></svg>
          <span>06. Verdict & Grounding</span>
        </button>
      </div><div style="font-size: 11px; font-family: var(--font-mono); color: var(--text-muted);" id="inspectorClipMeta">
        Inspecting Clip Telemetry
      </div>
    </div>

    <!-- Pane 1: Ingestion -->
    <div class="inspector-pane" id="pane-1">
      <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 16px;">
        <div class="summary-card">
          <div class="summary-card-label">Duration & Stream Container</div>
          <div id="p1Duration" style="font-size: 16px; font-weight: 700; font-family: var(--font-mono);">--</div>
        </div>
        <div class="summary-card">
          <div class="summary-card-label">Extracted Keyframe Buffer</div>
          <div id="p1FramesCount" style="font-size: 16px; font-weight: 700; font-family: var(--font-mono);">--</div>
        </div>
        <div class="summary-card">
          <div class="summary-card-label">Uploaded Timestamp</div>
          <div id="p1Timestamp" style="font-size: 14px; font-weight: 600; font-family: var(--font-mono);">--</div>
        </div>
      </div>
      <div class="code-display" id="p1RawMeta">Loading ingestion telemetry...</div>
    </div>

    <!-- Pane 2: Vision & PaddleOCR -->
    <div class="inspector-pane" id="pane-2">
      <div id="sceneContextBanner" style="display: none; background: rgba(0, 240, 255, 0.08); border: 1px solid rgba(0, 240, 255, 0.3); border-radius: 10px; padding: 12px 16px; margin-bottom: 14px; font-size: 13px;">
        <span style="color: var(--cyan); font-weight: 700; text-transform: uppercase; font-size: 11px; display: block; margin-bottom: 4px;">Visual Scene Context</span>
        <span id="sceneContextText"></span>
      </div>

      <div style="font-size: 12px; font-weight: 700; color: var(--text-secondary); margin-bottom: 8px;">Extracted Video Keyframe Filmstrip:</div>
      <div class="keyframe-filmstrip" id="keyframeFilmstrip">
        <div style="color: var(--text-muted); font-size: 12px;">No keyframe frames found on disk for this clip.</div>
      </div>

      <div style="font-size: 12px; font-weight: 700; color: var(--text-secondary); margin: 20px 0 8px;">PaddleOCR Deep Learning Text Stream:</div>
      <div class="code-display" id="ocrStreamDisplay">No on-screen text recognized for this clip.</div>
    </div>

    <!-- Pane 3: Whisper Speech ASR -->
    <div class="inspector-pane" id="pane-3">
      <div style="font-size: 12px; font-weight: 700; color: var(--text-secondary); margin-bottom: 8px;">Faster-Whisper Acoustic Speech Transcript with Millisecond Timestamps:</div>
      <div class="code-display" id="whisperStreamDisplay">No audio transcript recorded for this clip.</div>
    </div>

    <!-- Pane 4: MCIE Fusion Core -->
    <div class="inspector-pane active" id="pane-4">
      <div style="display: grid; grid-template-columns: 2fr 1fr; gap: 16px; margin-bottom: 16px;">
        <div class="summary-card" style="border-color: rgba(179, 136, 255, 0.3); background: rgba(22, 18, 48, 0.6);">
          <div class="summary-card-label" style="color: var(--purple);">Synthesized Verification Target</div>
          <div id="mcieVerificationTarget" style="font-size: 15px; font-weight: 700; color: #fff;">--</div>
        </div>
        <div class="summary-card" style="border-color: rgba(0, 230, 118, 0.3);">
          <div class="summary-card-label" style="color: var(--emerald);">Fusion Confidence Score</div>
          <div id="mcieConfidenceScore" style="font-size: 22px; font-weight: 800; font-family: var(--font-mono); color: var(--emerald);">--</div>
        </div>
      </div>

      <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 16px;">
        <div class="summary-card">
          <div class="summary-card-label">Explicit vs. Implied Claim Breakdown</div>
          <div class="code-display" id="mcieClaimsJson" style="max-height: 240px;">{}</div>
        </div>
        <div class="summary-card">
          <div class="summary-card-label">Extracted Named Entities (People, Schemes, Events)</div>
          <div class="code-display" id="mcieEntitiesJson" style="max-height: 240px;">{}</div>
        </div>
      </div>
    </div>

    <!-- Pane 5: VPG Payload -->
    <div class="inspector-pane" id="pane-5">
      <div class="summary-card" style="margin-bottom: 14px;">
        <div class="summary-card-label">Synthesized Search Grounding Query</div>
        <div id="vpgSearchQuery" style="font-size: 14px; font-weight: 600; color: var(--cyan); font-family: var(--font-mono);">--</div>
      </div>
      <div style="font-size: 12px; font-weight: 700; color: var(--text-secondary); margin-bottom: 8px;">Compiled Verification Package (VPG JSON Payload):</div>
      <div class="code-display" id="vpgRawPackageDisplay">{}</div>
    </div>

    <!-- Pane 6: Grounded Verdict -->
    <div class="inspector-pane" id="pane-6">
      <div class="verdict-hero">
        <div class="verdict-summary-side">
          <div style="display: flex; align-items: center; justify-content: space-between;">
            <div id="vBadgeDisplay" class="verdict-badge-lg v-inconclusive">INCONCLUSIVE</div>
            <div style="font-family: var(--font-mono); font-size: 13px;" id="vConfidenceText">Confidence: 0%</div>
          </div>

          <div class="summary-card">
            <div class="summary-card-label">Verified Video Claim Under Scrutiny</div>
            <div id="vClaimTextDisplay" style="font-size: 14px; font-weight: 600; color: #fff;">--</div>
          </div>

          <div class="summary-card">
            <div class="summary-card-label">2-Sentence Mobile Summary</div>
            <div id="vShortSummary" style="font-size: 13px; line-height: 1.5; color: #E2E8F0;">--</div>
          </div>

          <div class="summary-card">
            <div class="summary-card-label">Detailed Grounded Reasoning Breakdown</div>
            <div id="vDetailedSummary" style="font-size: 12.5px; line-height: 1.6; color: var(--text-secondary);">--</div>
          </div>

          <div class="summary-card">
            <div class="summary-card-label">Grounded Web Evidence Sources</div>
            <div id="vSourcesList" style="display: flex; flex-direction: column; gap: 8px;">
              <div style="color: var(--text-muted); font-size: 12px;">No external sources cited.</div>
            </div>
          </div>
        </div>
      </div>
    </div>

  </section>

</main>

<!-- Slide-Out Recordings Drawer -->
<div class="drawer-backdrop" id="drawerBackdrop" onclick="closeDrawer()"></div>
<aside class="history-drawer" id="historyDrawer">
  <div class="drawer-header">
    <div class="drawer-title-group">
      <span style="font-size: 15px; font-weight: 800;">Recorded Clips History</span>
      <span class="brand-badge" id="drawerBadgeTotal">0</span>
    </div>
    <button class="drawer-close-btn" onclick="closeDrawer()" aria-label="Close recorded clips history drawer">✕</button>
  </div>

  <div class="drawer-search-bar">
    <input type="text" class="drawer-search-input" id="drawerSearch" placeholder="Search clips by claim or ID..." oninput="filterDrawerList()">
  </div>

  <div class="drawer-filter-chips">
    <button class="filter-chip active" onclick="setDrawerFilter('ALL', this)">All</button>
    <button class="filter-chip" onclick="setDrawerFilter('TRUE', this)">True</button>
    <button class="filter-chip" onclick="setDrawerFilter('FALSE', this)">False</button>
    <button class="filter-chip" onclick="setDrawerFilter('MISLEADING', this)">Misleading</button>
    <button class="filter-chip" onclick="setDrawerFilter('INCONCLUSIVE', this)">Inconclusive</button>
  </div>

  <div class="drawer-list" id="drawerList">
    <div style="color: var(--text-muted); font-size: 12px; padding: 12px;">Loading recordings...</div>
  </div>
</aside>

<!-- Lightbox Modal -->
<div class="modal-overlay" id="lightboxModal" onclick="closeLightbox()">
  <div class="modal-content" onclick="event.stopPropagation()">
    <img src="" id="lightboxImg" class="modal-img" alt="Keyframe Preview">
  </div>
</div>

<script>
// ─────────────────────────────────────────────────────────────────────────────
// TELEMETRY STATE & REPLAY ENGINE
// ─────────────────────────────────────────────────────────────────────────────
let autoSync = true;
let currentClipId = null;
let currentTelemetry = null;
let recentClipsCache = [];
let activeDrawerFilter = 'ALL';
let flowAnimationActive = true;
let activeStageNum = 4;
let userExpandedStage = 4; // Default to MCIE Fusion Core
let userSelectedStage = null;

// ─────────────────────────────────────────────────────────────────────────────
// CANVAS MEDIA PACKET PARTICLE ENGINE
// ─────────────────────────────────────────────────────────────────────────────
const canvas = document.getElementById('packetCanvas');
const ctx = canvas.getContext('2d');
let packets = [];
let animFrameId = null;

// Node Positions (percentage of arena width/height)
const NODE_COORDS = {
  1: { x: 0.095, y: 0.48 }, // Demuxing
  2: { x: 0.295, y: 0.26 }, // Vision & OCR
  3: { x: 0.295, y: 0.68 }, // Whisper Speech
  4: { x: 0.500, y: 0.48 }, // Claim Alignment
  5: { x: 0.705, y: 0.48 }, // Verification Package
  6: { x: 0.905, y: 0.48 }  // Verdict & Grounding
};

// Wire Conduits connecting nodes
const CONDUITS = [
  { from: 1, to: 2, type: 'frame', fill: 0, state: 'idle', rgb: [108, 196, 154] },
  { from: 1, to: 3, type: 'audio', fill: 0, state: 'idle', rgb: [225, 231, 107] },
  { from: 2, to: 4, type: 'token_vision', fill: 0, state: 'idle', rgb: [108, 196, 154] },
  { from: 3, to: 4, type: 'token_speech', fill: 0, state: 'idle', rgb: [225, 231, 107] },
  { from: 4, to: 5, type: 'fused_claim', fill: 0, state: 'idle', rgb: [240, 133, 154] },
  { from: 5, to: 6, type: 'vpg_pkg', fill: 0, state: 'idle', rgb: [143, 220, 184] }
];

function resizeCanvas() {
  const arena = document.getElementById('circuitArena');
  const dpr = window.devicePixelRatio || 1;
  canvas.width = arena.clientWidth * dpr;
  canvas.height = arena.clientHeight * dpr;
  ctx.scale(dpr, dpr);
  positionDomNodes();
}

function positionDomNodes() {
  const arena = document.getElementById('circuitArena');
  if (!arena) return;
  const w = arena.clientWidth || arena.getBoundingClientRect().width || 1200;
  const h = arena.clientHeight || arena.getBoundingClientRect().height || 460;

  for (let i = 1; i <= 6; i++) {
    const el = document.getElementById(`node-0${i}`);
    if (el) {
      el.style.left = `${NODE_COORDS[i].x * w}px`;
      el.style.top = `${NODE_COORDS[i].y * h}px`;
    }
  }
}

const STAGE_SHORT = ['', 'Ingest', 'Vision', 'Speech', 'Fusion', 'Package', 'Verdict'];
const PALETTE = {
  frame: [108, 196, 154], token_vision: [108, 196, 154],
  audio: [225, 231, 107], token_speech: [225, 231, 107],
  fused_claim: [240, 133, 154], vpg_pkg: [143, 220, 184]
};
const FILL_TARGET = { done: 1, live: 1, armed: 0.16, idle: 0 };
const rgba = (c, a) => `rgba(${c[0]}, ${c[1]}, ${c[2]}, ${a})`;

// Live pipeline position. Packets may only travel as far as the pipeline has actually progressed.
const pipe = { level: 1, proc: false, done: false, lastLevel: null };
let railFill = 0;
let lastTs = 0;
let nextSweep = 0;

// done  = target stage finished      -> wire fully lit, no traffic
// live  = data is entering the stage that is processing right now -> flowing packets
// armed = source finished, target still waiting -> short lit stub, no traffic
// idle  = pipeline has not reached this wire yet -> dark
function conduitState(c) {
  if (pipe.done || c.to < pipe.level) return 'done';
  if (pipe.proc && c.to === pipe.level) return 'live';
  if (c.from < pipe.level) return 'armed';
  return 'idle';
}

function getPorts(c, w, h) {
  const a = NODE_COORDS[c.from], b = NODE_COORDS[c.to];
  const ea = document.getElementById(`node-0${c.from}`);
  const eb = document.getElementById(`node-0${c.to}`);
  const hwA = (ea ? ea.offsetWidth : 236) / 2;
  const hwB = (eb ? eb.offsetWidth : 236) / 2;
  return { p0: { x: a.x * w + hwA + 3, y: a.y * h }, p3: { x: b.x * w - hwB - 3, y: b.y * h } };
}

function bezierPts(p0, p3) {
  const dx = p3.x - p0.x;
  return [p0, { x: p0.x + dx * 0.5, y: p0.y }, { x: p3.x - dx * 0.5, y: p3.y }, p3];
}

function flashNode(n) {
  const el = document.getElementById(`node-0${n}`);
  if (!el) return;
  el.classList.remove('recv');
  void el.offsetWidth;
  el.classList.add('recv');
  setTimeout(() => el.classList.remove('recv'), 1000);
}

function easeInOut(p) { return p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2; }

class MediaPacket {
  constructor(conduit, speedMult = 1) {
    this.c = conduit;
    this.rgb = PALETTE[conduit.type] || [255, 255, 255];
    this.progress = 0;
    this.speed = (0.0075 + Math.random() * 0.002) * speedMult;
    this.trail = [];
    this.size = conduit.type === 'fused_claim' ? 5 : 4;
  }

  update(k) {
    this.progress += this.speed * k;
    if (this.progress >= 1) { flashNode(this.c.to); return false; }
    return true;
  }

  draw(w, h) {
    const { p0, p3 } = getPorts(this.c, w, h);
    const [a, b, c2, d] = bezierPts(p0, p3);
    const pt = getCubicBezierXY(easeInOut(this.progress), a, b, c2, d);
    this.trail.push(pt);
    if (this.trail.length > 16) this.trail.shift();

    ctx.save();
    ctx.lineCap = 'round';
    for (let i = 1; i < this.trail.length; i++) {
      const f = i / this.trail.length;
      ctx.beginPath();
      ctx.moveTo(this.trail[i - 1].x, this.trail[i - 1].y);
      ctx.lineTo(this.trail[i].x, this.trail[i].y);
      ctx.strokeStyle = rgba(this.rgb, f * 0.55);
      ctx.lineWidth = this.size * f * 1.5;
      ctx.stroke();
    }
    ctx.globalCompositeOperation = 'lighter';
    const g = ctx.createRadialGradient(pt.x, pt.y, 0, pt.x, pt.y, this.size * 4.5);
    g.addColorStop(0, rgba(this.rgb, 0.6));
    g.addColorStop(1, rgba(this.rgb, 0));
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, this.size * 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalCompositeOperation = 'source-over';
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, this.size * 0.75, 0, Math.PI * 2);
    ctx.fillStyle = '#FFFFFF';
    ctx.fill();
    ctx.restore();
  }
}

function getCubicBezierXY(t, p0, p1, p2, p3) {
  const mt = 1 - t;
  const mt2 = mt * mt;
  const mt3 = mt2 * mt;
  const t2 = t * t;
  const t3 = t2 * t;
  return {
    x: mt3 * p0.x + 3 * mt2 * t * p1.x + 3 * mt * t2 * p2.x + t3 * p3.x,
    y: mt3 * p0.y + 3 * mt2 * t * p1.y + 3 * mt * t2 * p2.y + t3 * p3.y
  };
}

function drawConduit(c, ts) {
  const [p0, p1, p2, p3] = bezierPts(c.ports.p0, c.ports.p3);
  ctx.save();
  ctx.lineCap = 'round';

  // dark base wire
  ctx.beginPath();
  ctx.moveTo(p0.x, p0.y);
  ctx.bezierCurveTo(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.09)';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // lit part of the wire (draws itself towards the next stage)
  if (c.fill > 0.01) {
    const n = 32;
    ctx.beginPath();
    for (let i = 0; i <= n; i++) {
      const pt = getCubicBezierXY(c.fill * i / n, p0, p1, p2, p3);
      if (i === 0) ctx.moveTo(pt.x, pt.y); else ctx.lineTo(pt.x, pt.y);
    }
    const alpha = c.state === 'live' ? 0.95 : (c.state === 'done' ? 0.5 : 0.4);
    ctx.strokeStyle = rgba(c.rgb, alpha);
    ctx.lineWidth = c.state === 'live' ? 2.4 : 1.8;
    ctx.shadowColor = rgba(c.rgb, 0.8);
    ctx.shadowBlur = c.state === 'live' ? 12 : 5;
    ctx.stroke();
  }

  // glowing tip while the wire is still drawing itself towards the next stage
  if (c.fill > 0.02 && c.fill < 0.985 && FILL_TARGET[c.state] > c.fill) {
    const tip = getCubicBezierXY(c.fill, p0, p1, p2, p3);
    ctx.shadowBlur = 0;
    const tg = ctx.createRadialGradient(tip.x, tip.y, 0, tip.x, tip.y, 14);
    tg.addColorStop(0, rgba(c.rgb, 0.9));
    tg.addColorStop(1, rgba(c.rgb, 0));
    ctx.fillStyle = tg;
    ctx.beginPath();
    ctx.arc(tip.x, tip.y, 14, 0, Math.PI * 2);
    ctx.fill();
  }

  // marching dashes show direction of travel on the live wire
  if (c.state === 'live' && c.fill > 0.9) {
    ctx.beginPath();
    ctx.moveTo(p0.x, p0.y);
    ctx.bezierCurveTo(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y);
    ctx.setLineDash([2, 14]);
    ctx.lineDashOffset = -ts * 0.022;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.55)';
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  ctx.restore();

  // port dots on the card edges
  [p0, p3].forEach((p, idx) => {
    const lit = idx === 0 ? (c.state !== 'idle') : (c.state === 'done' || c.state === 'live');
    ctx.beginPath();
    ctx.arc(p.x, p.y, lit ? 3.6 : 2.6, 0, Math.PI * 2);
    ctx.fillStyle = lit ? rgba(c.rgb, 0.95) : 'rgba(255, 255, 255, 0.18)';
    ctx.fill();
  });
}

// Progress rail along the bottom of the arena
function drawRail(w, h, ts, k) {
  const prog = pipe.done ? 1 : (pipe.level - 1 + (pipe.proc ? 0.5 : 0)) / 5;
  railFill += (prog - railFill) * Math.min(1, 0.03 * k);
  const x0 = w * 0.08, x1 = w * 0.92, y = h - 32;
  ctx.save();
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(x0, y);
  ctx.lineTo(x1, y);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.10)';
  ctx.lineWidth = 3;
  ctx.stroke();
  if (railFill > 0.005) {
    const grad = ctx.createLinearGradient(x0, 0, x1, 0);
    grad.addColorStop(0, 'rgba(108, 196, 154, 0.95)');
    grad.addColorStop(0.5, 'rgba(225, 231, 107, 0.95)');
    grad.addColorStop(1, 'rgba(240, 133, 154, 0.95)');
    ctx.beginPath();
    ctx.moveTo(x0, y);
    ctx.lineTo(x0 + (x1 - x0) * railFill, y);
    ctx.strokeStyle = grad;
    ctx.shadowColor = 'rgba(225, 231, 107, 0.5)';
    ctx.shadowBlur = 10;
    ctx.stroke();
    ctx.shadowBlur = 0;
  }
  ctx.font = '600 10.5px Inter, system-ui, sans-serif';
  ctx.textAlign = 'center';
  for (let i = 1; i <= 6; i++) {
    const x = x0 + (x1 - x0) * (i - 1) / 5;
    const done = pipe.done || i < pipe.level;
    const cur = !pipe.done && i === pipe.level;
    ctx.beginPath();
    ctx.arc(x, y, cur ? 5.5 + Math.sin(ts * 0.006) * 1.2 : 4.2, 0, Math.PI * 2);
    ctx.fillStyle = done ? 'rgba(143, 220, 184, 1)' : (cur ? '#FFFFFF' : 'rgba(255, 255, 255, 0.16)');
    ctx.fill();
    ctx.fillStyle = (done || cur) ? 'rgba(255, 255, 255, 0.78)' : 'rgba(255, 255, 255, 0.36)';
    ctx.fillText(`${i} · ${STAGE_SHORT[i]}`, x, y + 20);
  }
  ctx.restore();
}

function runSweep() {
  // finished pipeline: one calm wave that follows the real stage order, then silence
  [[0, 1], [2, 3], [4], [5]].forEach((grp, gi) => {
    setTimeout(() => {
      if (!pipe.done || !flowAnimationActive) return;
      grp.forEach(i => packets.push(new MediaPacket(CONDUITS[i], 0.9)));
    }, gi * 1500);
  });
}

function handoff(level) {
  // a stage just started: a quick surge goes into it, and ONLY into it
  if (level === 1) { flashNode(1); return; }
  CONDUITS.forEach(c => {
    if (c.to !== level) return;
    for (let i = 0; i < 5; i++) {
      setTimeout(() => packets.push(new MediaPacket(c, 1.25)), 350 + i * 150);
    }
  });
}

function renderPacketLoop(ts) {
  ts = ts || performance.now();
  const arena = document.getElementById('circuitArena');
  if (!arena) return;
  const w = arena.clientWidth;
  const h = arena.clientHeight;
  const dt = Math.min(50, ts - (lastTs || ts));
  lastTs = ts;
  const k = dt / 16.67;   // frame-rate independent speed

  ctx.clearRect(0, 0, w, h);
  CONDUITS.forEach(c => {
    c.state = conduitState(c);
    c.fill += (FILL_TARGET[c.state] - c.fill) * Math.min(1, 0.035 * k);
    c.ports = getPorts(c, w, h);
  });
  CONDUITS.forEach(c => drawConduit(c, ts));
  drawRail(w, h, ts, k);

  if (flowAnimationActive) {
    CONDUITS.forEach(c => {
      if (c.state === 'live' && c.fill > 0.85 && Math.random() < 0.03 * k) packets.push(new MediaPacket(c));
    });
    if (pipe.done && ts > nextSweep) { nextSweep = ts + 9000; runSweep(); }
    for (let i = packets.length - 1; i >= 0; i--) {
      if (packets[i].update(k)) packets[i].draw(w, h);
      else packets.splice(i, 1);
    }
  } else if (packets.length) {
    packets.length = 0;
  }
  requestAnimationFrame(renderPacketLoop);
}

function toggleFlowAnimation() {
  flowAnimationActive = !flowAnimationActive;
  const btn = document.getElementById('btnFlowToggle');
  if (flowAnimationActive) {
    btn.className = 'action-btn active';
    btn.innerHTML = '<svg class="btn-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg><span>Flow: Active</span>';
  } else {
    btn.className = 'action-btn';
    btn.innerHTML = '<svg class="btn-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg><span>Flow: Paused</span>';
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// STAGE INSPECTION SELECTION
// ─────────────────────────────────────────────────────────────────────────────
function switchInspectorPane(stageNum) {
  for (let i = 1; i <= 6; i++) {
    const tabEl = document.getElementById(`tab-btn-${i}`);
    const paneEl = document.getElementById(`pane-${i}`);
    if (tabEl && paneEl) {
      if (i === stageNum) {
        tabEl.classList.add('active');
        paneEl.classList.add('active');
      } else {
        tabEl.classList.remove('active');
        paneEl.classList.remove('active');
      }
    }
  }
}

function selectStage(stageNum) {
  const isProc = document.body.classList.contains('is-processing');
  userSelectedStage = stageNum;
  activeStageNum = stageNum;

  // Clicking an already expanded card toggles it; otherwise expand this card
  if (userExpandedStage === stageNum) {
    userExpandedStage = null;
  } else {
    userExpandedStage = stageNum;
  }

  // Update arena nodes: selected state and expanded state
  for (let i = 1; i <= 6; i++) {
    const nodeEl = document.getElementById(`node-0${i}`);
    if (!nodeEl) continue;

    if (i === stageNum) {
      nodeEl.classList.add('selected');
    } else {
      nodeEl.classList.remove('selected');
    }

    if (i === userExpandedStage) {
      nodeEl.classList.add('expanded');
    } else {
      nodeEl.classList.remove('expanded');
    }
  }

  // Update Inspector Tab & Pane
  switchInspectorPane(stageNum);
}

// ─────────────────────────────────────────────────────────────────────────────
// TIME & DATE FORMATTING
// ─────────────────────────────────────────────────────────────────────────────
function parseUtcDate(dateStr) {
  if (!dateStr) return null;
  let s = String(dateStr).trim().replace(' ', 'T');
  if (!s.endsWith('Z') && !/[+-][0-9]{2}:?[0-9]{2}$/.test(s)) {
    s += 'Z';
  }
  const d = new Date(s);
  return isNaN(d.getTime()) ? null : d;
}

function formatDrawerTime(dateStr) {
  const d = parseUtcDate(dateStr);
  if (!d) return '';
  const now = new Date();
  const isToday = d.toDateString() === now.toDateString();
  const timePart = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: true });

  const yesterday = new Date(now);
  yesterday.setDate(now.getDate() - 1);
  const isYesterday = d.toDateString() === yesterday.toDateString();

  if (isToday) return timePart;
  if (isYesterday) return `Yesterday ${timePart}`;
  const monthDay = d.toLocaleDateString([], { month: 'short', day: 'numeric' });
  return `${monthDay} ${timePart}`;
}

function formatDetailTimestamp(dateStr) {
  const d = parseUtcDate(dateStr);
  if (!d) return '--';
  const full = d.toLocaleString([], {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: true
  });

  const diffMs = Date.now() - d.getTime();
  const diffSec = Math.floor(diffMs / 1000);
  let rel = '';
  if (diffSec < 60 && diffSec >= 0) {
    rel = 'just now';
  } else if (diffSec < 3600 && diffSec >= 0) {
    rel = `${Math.floor(diffSec / 60)}m ago`;
  } else if (diffSec < 86400 && diffSec >= 0) {
    rel = `${Math.floor(diffSec / 3600)}h ago`;
  } else if (diffSec >= 86400) {
    rel = `${Math.floor(diffSec / 86400)}d ago`;
  }
  return rel ? `${full} (${rel})` : full;
}

// DATA FETCHING & SYNCHRONIZATION
// ─────────────────────────────────────────────────────────────────────────────
async function fetchStats() {
  try {
    const res = await fetch('/api/v1/dashboard/stats');
    if (!res.ok) return;
    const data = await res.json();
    document.getElementById('mTotalClips').textContent = data.total_clips;
    document.getElementById('mTrueCount').textContent = data.verdicts.TRUE || 0;
    document.getElementById('mMisleadingCount').textContent = data.verdicts.MISLEADING || 0;
    document.getElementById('mFalseCount').textContent = data.verdicts.FALSE || 0;
    document.getElementById('drawerCount').textContent = data.total_clips;
    document.getElementById('drawerBadgeTotal').textContent = data.total_clips;
  } catch (err) {
    console.error('Stats fetch error:', err);
  }
}

async function fetchLiveTelemetry() {
  try {
    const res = await fetch('/api/v1/dashboard/live');
    if (!res.ok) return;
    const data = await res.json();

    recentClipsCache = data.recent || [];
    renderDrawerList(recentClipsCache);

    if (data.latest && (!currentClipId || autoSync)) {
      if (currentClipId && currentClipId !== data.latest.clip_id) {
        userSelectedStage = null;
        userExpandedStage = null;
      }
      renderClipTelemetry(data.latest);
    }
  } catch (err) {
    console.error('Live telemetry error:', err);
  }
}

async function selectClip(clipId) {
  try {
    currentClipId = clipId;
    autoSync = false;
    updateSyncButtonState();

    const res = await fetch(`/api/v1/dashboard/clip/${clipId}`);
    if (!res.ok) return;
    const data = await res.json();
    renderClipTelemetry(data);
    nextSweep = performance.now() + 200;
  } catch (err) {
    console.error('Select clip error:', err);
  }
}

function renderClipTelemetry(clip) {
  if (!clip) return;
  currentClipId = clip.clip_id;
  currentTelemetry = clip;

  document.getElementById('telemetryClipId').textContent = clip.clip_id.substring(0, 14) + '...';
  const stageName = (clip.stage || clip.status || 'COMPLETED').toUpperCase();
  document.getElementById('mCurrentStage').textContent = stageName;
  document.getElementById('inspectorClipMeta').textContent = `Clip ID: ${clip.clip_id}`;

  // Update Node Meters and Badges based on pipeline stage
  updateNodePipelineStatus(clip.stage, clip.status);

  // Pane 1: Ingestion
  document.getElementById('p1Duration').textContent = clip.duration_sec ? `${clip.duration_sec.toFixed(1)}s` : 'Unknown';
  document.getElementById('p1FramesCount').textContent = `${clip.keyframes.length} candidate frames`;
  document.getElementById('p1Timestamp').textContent = formatDetailTimestamp(clip.uploaded_at);
  document.getElementById('p1RawMeta').textContent = JSON.stringify({
    clip_id: clip.clip_id,
    status: clip.status,
    stage: clip.stage,
    duration_sec: clip.duration_sec,
    uploaded_at: clip.uploaded_at,
    error_message: clip.error_message
  }, null, 2);

  // Pane 2: Vision & OCR
  const filmstrip = document.getElementById('keyframeFilmstrip');
  if (clip.keyframes.length === 0) {
    filmstrip.innerHTML = '<div style="color: var(--text-muted); font-size: 12px;">No keyframe frames found on disk for this clip.</div>';
  } else {
    filmstrip.innerHTML = clip.keyframes.map((kf, i) => `
      <div class="filmstrip-card" onclick="openLightbox('${kf.url}')">
        <img class="filmstrip-img" src="${kf.url}" alt="${kf.filename}" loading="lazy">
        <div class="filmstrip-meta">
          <span>Frame #${i + 1}</span>
          <span>${kf.filename}</span>
        </div>
      </div>
    `).join('');
  }

  const sceneBanner = document.getElementById('sceneContextBanner');
  if (clip.preprocessing && clip.preprocessing.scene_summary) {
    sceneBanner.style.display = 'block';
    document.getElementById('sceneContextText').textContent = `"${clip.preprocessing.scene_summary}"`;
  } else {
    sceneBanner.style.display = 'none';
  }

  document.getElementById('ocrStreamDisplay').textContent = clip.preprocessing.ocr_text || 'No on-screen text recognized for this clip.';

  // Pane 3: Speech
  const speechDisplay = document.getElementById('whisperStreamDisplay');
  if (clip.preprocessing.whisper_segments && clip.preprocessing.whisper_segments.length > 0) {
    speechDisplay.textContent = clip.preprocessing.whisper_segments.map(s => 
      `[${(s.start || 0).toFixed(2)}s - ${(s.end || 0).toFixed(2)}s] ${s.text || ''}`
    ).join('\\n');
  } else {
    speechDisplay.textContent = clip.preprocessing.speech_transcript || 'No speech transcript recorded for this clip.';
  }

  // Pane 4: MCIE Fusion Core
  document.getElementById('mcieVerificationTarget').textContent = clip.mcie.verification_target || 'General Verification Target';
  document.getElementById('mcieConfidenceScore').textContent = clip.mcie.mcie_confidence ? `${(clip.mcie.mcie_confidence * 100).toFixed(0)}%` : '--';
  document.getElementById('mcieClaimsJson').textContent = JSON.stringify({
    explicit_claims: clip.mcie.explicit_claims || [],
    implied_claims: clip.mcie.implied_claims || []
  }, null, 2);
  document.getElementById('mcieEntitiesJson').textContent = JSON.stringify(clip.mcie.entities || {}, null, 2);

  // Pane 5: VPG
  document.getElementById('vpgSearchQuery').textContent = clip.vpg.verification_query || 'Formulating targeted search query...';
  document.getElementById('vpgRawPackageDisplay').textContent = JSON.stringify(clip.vpg.raw_package || {}, null, 2);

  // Pane 6: Grounded Verdict
  const v = clip.verdict;
  const badge = document.getElementById('vBadgeDisplay');
  const vText = (v.verdict || 'INCONCLUSIVE').toUpperCase();
  badge.textContent = vText;
  badge.className = 'verdict-badge-lg ' + (
    vText === 'TRUE' ? 'v-true' :
    vText === 'FALSE' ? 'v-false' :
    vText === 'MISLEADING' ? 'v-misleading' : 'v-inconclusive'
  );

  document.getElementById('vConfidenceText').textContent = `Confidence: ${v.confidence || 0}%`;
  document.getElementById('vClaimTextDisplay').textContent = v.claim_text || 'Claim under verification';
  document.getElementById('vShortSummary').textContent = v.short_summary || v.summary || 'Summary pending.';
  document.getElementById('vDetailedSummary').textContent = v.detailed_summary || v.summary || 'Detailed breakdown pending.';

  const sourcesList = document.getElementById('vSourcesList');
  if (v.sources && v.sources.length > 0) {
    sourcesList.innerHTML = v.sources.map(s => `
      <a href="${s.url}" target="_blank" rel="noopener noreferrer" style="text-decoration: none; color: inherit;">
        <div style="background: rgba(255,255,255,0.06); border: 1px solid var(--border-subtle); border-radius: 8px; padding: 10px 14px; display: flex; align-items: center; justify-content: space-between; transition: all 0.2s;">
          <span style="font-weight: 700; font-size: 12.5px; color: var(--cyan);">${s.name || 'Verified Source'}</span>
          <span style="font-size: 11px; color: var(--text-muted); font-family: var(--font-mono);">${s.url ? s.url.substring(0, 42) + '...' : ''} ↗</span>
        </div>
      </a>
    `).join('');
  } else {
    sourcesList.innerHTML = '<div style="color: var(--text-muted); font-size: 12px;">No external sources cited.</div>';
  }
}

let isSimulationRunning = false;
let simulationTimer = null;
let demoPrevAutoSync = true;
let DEMO_BTN_IDLE = '';

function toggleMetricsMenu(e) {
  if (e) e.stopPropagation();
  const menu = document.getElementById('metricsMenu');
  const btn = document.getElementById('btnMetrics');
  if (menu) {
    const isOpen = menu.classList.toggle('open');
    if (btn) btn.classList.toggle('active', isOpen);
  }
}

document.addEventListener('click', (e) => {
  const menu = document.getElementById('metricsMenu');
  const btn = document.getElementById('btnMetrics');
  if (menu && menu.classList.contains('open') && !menu.contains(e.target) && e.target !== btn) {
    menu.classList.remove('open');
    if (btn) btn.classList.remove('active');
  }
});

function updateNodePipelineStatus(stage, status) {
  const stageMap = {
    'ingestion': 1,
    'demux': 1,
    'preprocessing': 2,
    'vision': 2,
    'ocr': 2,
    'paddleocr': 2,
    'speech': 3,
    'audio': 3,
    'whisper': 3,
    'asr': 3,
    'mcie': 4,
    'fusion': 4,
    'vpg': 5,
    'payload': 5,
    'reasoning': 6,
    'verdict': 6,
    'completed': 6
  };
  const activeLevel = stageMap[stage] !== undefined ? stageMap[stage] : (status === 'completed' ? 6 : 1);
  const isProc = (status === 'processing');

  // keep the particle engine in sync with the real pipeline position
  const prevLevel = pipe.lastLevel;
  const wasDone = pipe.done;
  pipe.level = activeLevel;
  pipe.proc = isProc;
  pipe.done = (status === 'completed');
  if (prevLevel !== null && isProc && activeLevel > prevLevel) handoff(activeLevel);
  if (pipe.done && !wasDone) { nextSweep = performance.now() + 1200; if (prevLevel !== null) flashNode(6); }
  pipe.lastLevel = activeLevel;

  if (isProc) {
    document.body.classList.add('is-processing');
  } else {
    document.body.classList.remove('is-processing');
  }

  // If user selected a stage to view, display that; otherwise follow live activeLevel
  const currentViewStage = userSelectedStage !== null ? userSelectedStage : activeLevel;
  activeStageNum = currentViewStage;

  for (let i = 1; i <= 6; i++) {
    const nodeEl = document.getElementById(`node-0${i}`);
    const badgeEl = document.getElementById(`badge-0${i}`);
    if (!nodeEl || !badgeEl) continue;

    const isCore = (i === 4);
    const baseClass = 'stage-node-box' + (isCore ? ' core-ip' : '');

    const isActivelyProcessing = (isProc && i === activeLevel);
    const isSelected = (i === activeStageNum);
    const isExpanded = (userExpandedStage !== null ? (i === userExpandedStage) : (isProc ? (i === activeLevel) : isSelected));

    let statusClass = 'queued';
    if (isActivelyProcessing) {
      statusClass = 'active';
      badgeEl.innerHTML = '<span class="heartbeat-dot"></span>ACTIVE';
    } else if (i < activeLevel || status === 'completed') {
      statusClass = 'completed';
      badgeEl.textContent = 'DONE';
    } else {
      statusClass = 'queued';
      badgeEl.textContent = 'QUEUED';
    }

    nodeEl.className = `${baseClass} ${statusClass}` + (isSelected ? ' selected' : '') + (isExpanded ? ' expanded' : '');
  }

  // Switch inspector pane: follow user choice or live active stage
  switchInspectorPane(currentViewStage);

  // Update status displays
  const stageMenuEl = document.getElementById('mCurrentStage');
  if (stageMenuEl) {
    if (isProc) {
      stageMenuEl.innerHTML = `<span style="display: inline-flex; align-items: center; gap: 6px;"><span class="heartbeat-dot"></span>${stage ? stage.toUpperCase() : 'PROCESSING'}</span>`;
    } else {
      stageMenuEl.textContent = (status || 'IDLE').toUpperCase();
    }
  }
}

function runPipelineDemoSequence() {
  if (isSimulationRunning) {
    clearTimeout(simulationTimer);
    isSimulationRunning = false;
    autoSync = demoPrevAutoSync;
    updateSyncButtonState();
    const btn = document.getElementById('btnDemoRun');
    if (btn) btn.innerHTML = '<svg class="btn-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg><span>Demo Run</span>';
    document.body.classList.remove('is-processing');
    if (currentTelemetry) renderClipTelemetry(currentTelemetry);
    return;
  }

  isSimulationRunning = true;
  const btn = document.getElementById('btnDemoRun');
  if (btn) btn.innerHTML = '<svg class="btn-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16"/></svg><span>Stop Demo</span>';
  demoPrevAutoSync = autoSync;
  autoSync = false;
  updateSyncButtonState();

  const demoSteps = [
    { stage: 'ingestion', status: 'processing', level: 1 },
    { stage: 'preprocessing', status: 'processing', level: 2 },
    { stage: 'speech', status: 'processing', level: 3 },
    { stage: 'mcie', status: 'processing', level: 4 },
    { stage: 'vpg', status: 'processing', level: 5 },
    { stage: 'reasoning', status: 'processing', level: 6 },
    { stage: 'completed', status: 'completed', level: 6 }
  ];

  userSelectedStage = null;
  userExpandedStage = null;
  let stepIdx = 0;
  function nextStep() {
    if (!isSimulationRunning) return;
    if (stepIdx < demoSteps.length) {
      const s = demoSteps[stepIdx];
      updateNodePipelineStatus(s.stage, s.status);
      stepIdx++;
      simulationTimer = setTimeout(nextStep, 5000);
    } else {
      isSimulationRunning = false;
      const b = document.getElementById('btnDemoRun');
      if (b) b.innerHTML = DEMO_BTN_IDLE;
      selectStage(6);
    }
  }
  nextStep();
}

// ─────────────────────────────────────────────────────────────────────────────
// SLIDE-OUT HISTORY DRAWER
// ─────────────────────────────────────────────────────────────────────────────
function openDrawer() {
  document.getElementById('historyDrawer').classList.add('open');
  document.getElementById('drawerBackdrop').classList.add('open');
}

function closeDrawer() {
  document.getElementById('historyDrawer').classList.remove('open');
  document.getElementById('drawerBackdrop').classList.remove('open');
}

function setDrawerFilter(filterVal, btnEl) {
  activeDrawerFilter = filterVal;
  document.querySelectorAll('.filter-chip').forEach(c => c.classList.remove('active'));
  if (btnEl) btnEl.classList.add('active');
  filterDrawerList();
}

function filterDrawerList() {
  const query = (document.getElementById('drawerSearch').value || '').toLowerCase();
  const filtered = recentClipsCache.filter(c => {
    const verdict = (c.verdict || 'INCONCLUSIVE').toUpperCase();
    if (activeDrawerFilter !== 'ALL' && verdict !== activeDrawerFilter) return false;
    if (query) {
      const claimMatch = (c.claim_text || '').toLowerCase().includes(query);
      const idMatch = (c.clip_id || '').toLowerCase().includes(query);
      return claimMatch || idMatch;
    }
    return true;
  });
  renderDrawerList(filtered);
}

function renderDrawerList(clips) {
  const container = document.getElementById('drawerList');
  if (!clips || clips.length === 0) {
    container.innerHTML = '<div style="color: var(--text-muted); font-size: 12px; padding: 12px;">No matching recordings found.</div>';
    return;
  }

  container.innerHTML = clips.map(c => {
    const vText = (c.verdict || 'PENDING').toUpperCase();
    const vClass = vText === 'TRUE' ? 'v-true' : vText === 'FALSE' ? 'v-false' : vText === 'MISLEADING' ? 'v-misleading' : 'v-inconclusive';
    const isSel = c.clip_id === currentClipId ? 'selected' : '';
    const timeStr = formatDrawerTime(c.uploaded_at);

    return `
      <div class="drawer-item ${isSel}" onclick="selectClip('${c.clip_id}')">
        <div class="drawer-item-top">
          <span class="verdict-badge-lg ${vClass}" style="font-size: 9.5px; padding: 2px 7px;">${vText}</span>
          <span style="font-size: 11px; font-family: var(--font-mono); color: var(--text-muted);">${timeStr}</span>
        </div>
        <div class="drawer-item-claim">${c.claim_text || 'Clip ' + c.clip_id.substring(0, 16) + '...'}</div>
        <div style="font-size: 10px; color: var(--cyan); margin-top: 4px; font-family: var(--font-mono);">
          ${c.keyframes_count || 0} frames extracted
        </div>
      </div>
    `;
  }).join('');
}

// ─────────────────────────────────────────────────────────────────────────────
// CONTROLS & LIGHTBOX
// ─────────────────────────────────────────────────────────────────────────────
function toggleAutoSync() {
  autoSync = !autoSync;
  updateSyncButtonState();
  if (autoSync) fetchLiveTelemetry();
}

function updateSyncButtonState() {
  const btn = document.getElementById('btnAutoSync');
  if (autoSync) {
    btn.className = 'action-btn active';
    btn.innerHTML = '<svg class="btn-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21.5 2v6h-6M21.34 15.57a10 10 0 1 1-.57-8.38l5.67-5.67"/></svg><span>Auto-Sync</span>';
  } else {
    btn.className = 'action-btn';
    btn.innerHTML = '<svg class="btn-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21.5 2v6h-6M21.34 15.57a10 10 0 1 1-.57-8.38l5.67-5.67"/></svg><span>Auto-Sync: Off</span>';
  }
}

function openLightbox(url) {
  document.getElementById('lightboxImg').src = url;
  document.getElementById('lightboxModal').classList.add('open');
}

function closeLightbox() {
  document.getElementById('lightboxModal').classList.remove('open');
}

// Keyboard shortcuts: Esc closes drawer/lightbox, H toggles drawer
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    closeDrawer();
    closeLightbox();
  } else if ((e.key === 'h' || e.key === 'H') && document.activeElement.tagName !== 'INPUT') {
    const drawer = document.getElementById('historyDrawer');
    if (drawer.classList.contains('open')) closeDrawer();
    else openDrawer();
  }
});

// Initialization
window.addEventListener('resize', resizeCanvas);
window.addEventListener('DOMContentLoaded', () => {
  DEMO_BTN_IDLE = document.getElementById('btnDemoRun').innerHTML;
  resizeCanvas();
  requestAnimationFrame(renderPacketLoop);
  fetchStats();
  fetchLiveTelemetry();
  setInterval(fetchStats, 5000);

  let livePollingTimer = null;
  async function pollLiveLoop() {
    if (autoSync && !isSimulationRunning) {
      await fetchLiveTelemetry();
    }
    const isProc = document.body.classList.contains('is-processing') || pipe.proc;
    const nextInterval = isProc ? 400 : 1200;
    livePollingTimer = setTimeout(pollLiveLoop, nextInterval);
  }
  livePollingTimer = setTimeout(pollLiveLoop, 1000);
});
</script>
</body>
</html>
"""