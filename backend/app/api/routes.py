from __future__ import annotations
from datetime import timezone
import logging
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Form, Header, BackgroundTasks, Depends, HTTPException, Query
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
import uuid
import json
import re
import aiofiles

from app.db.session import get_db, AsyncSessionLocal
from app.models.schemas import (
    ClipUploadResponse, ClipStatusResponse, VerdictResponse,
    HistoryResponse, HistoryItem, Clip, Claim, VerificationPackage,
    Verdict, ClaimVerdict, Source
)

from app.preprocessing import pipeline as preprocessing_pipeline
from app.mcie import (
    timeline_alignment, context_builder, visual_context, explicit_claim_detector,
    implied_claim_detector, entity_extraction, verification_target_selector,
    confidence_estimator, claim_ranker
)
from app.vpg import query_generator, keyframe_selector, metadata_attachment
from app.reasoning import gemini_client
from app.config import (
    ALLOWED_VIDEO_TYPES,
    DERIVED_DIR,
    ENABLE_EXPERIMENTAL_STUB_VERIFICATION,
    MAX_UPLOAD_BYTES,
    UPLOAD_CHUNK_BYTES,
    UPLOADS_DIR,
)

router = APIRouter(prefix="/api/v1")
logger = logging.getLogger(__name__)


def _safe_filename(filename: str | None) -> str:
    raw = (filename or "clip.mp4").replace("\\", "/")
    candidate = Path(raw).name
    return candidate if candidate not in {"", ".", ".."} else "clip.mp4"


def _clean_claim_text(claim_text: str | None, summary: str | None) -> str:
    raw = (claim_text or "").strip()
    if not raw or "no explicit claim detected" in raw.lower() or raw.lower() == "no claim detected":
        if summary:
            m = re.search(
                r"[Tt]he claim that (.+?) is (factually |true|false|misleading|incorrect|unsubstantiated|accurate|verified|untrue|bogus)",
                summary,
                re.IGNORECASE,
            )
            if m:
                extracted = m.group(1).strip()
                return extracted[0].upper() + extracted[1:]
            m2 = re.search(
                r"[Cc]laims that (.+?) are (factually |true|false|misleading|incorrect|unsubstantiated|accurate)",
                summary,
                re.IGNORECASE,
            )
            if m2:
                extracted = m2.group(1).strip()
                return extracted[0].upper() + extracted[1:]
            first_sentence = summary.split(".")[0].strip()
            if first_sentence and 10 <= len(first_sentence) <= 120:
                return first_sentence
        return "Claim under verification"
    return raw


async def _execute_verification(
    db: AsyncSession,
    clip: Clip,
    preproc_out: dict,
    clip_id: str,
    use_search: bool | None = None,
    api_key_override: str | None = None,
    model_override: str | None = None,
):
    """Common MCIE -> VPG -> Reasoning -> Verdict execution."""
    clip.duration_sec = preproc_out["artifacts"]["duration_sec"]
    await db.commit()

    if not ENABLE_EXPERIMENTAL_STUB_VERIFICATION:
        raise RuntimeError(
            "Preprocessing completed, but MCIE, VPG, and the reasoning provider are not yet "
            "implemented. Verification was stopped to avoid returning a fabricated verdict."
        )

    # Stage: MCIE
    clip.stage = "mcie"
    await db.commit()
    ta_out = await timeline_alignment.run(preproc_out)
    cb_out = await context_builder.run(ta_out)
    vc_out = await visual_context.run(
        cb_out,
        preproc_out,
        api_key_override=api_key_override,
        model_override=model_override,
    )
    ecd_out = await explicit_claim_detector.run(cb_out, vc_out)

    # Avoid redundant LLM quota consumption if an explicit claim was already confidently detected
    has_strong_explicit = bool(ecd_out.get("explicit_claims")) and any(
        c.get("confidence", 0) >= 0.7 for c in ecd_out.get("explicit_claims", [])
    )
    if has_strong_explicit:
        icd_out = {"implied_claims": []}
    else:
        icd_out = await implied_claim_detector.run(
            cb_out,
            vc_out,
            api_key_override=api_key_override,
            model_override=model_override,
        )

    cr_out = await claim_ranker.run(ecd_out, icd_out)
    primary_claim = cr_out.get("primary_claim")
    ee_out = await entity_extraction.run(ecd_out, icd_out, primary_claim=primary_claim)
    vts_out = await verification_target_selector.run(ecd_out, ee_out, icd_out, primary_claim=primary_claim)
    ce_out = await confidence_estimator.run(cb_out, ecd_out, icd_out)

    mcie_out = {
        "claim_id": str(uuid.uuid4()),
        **cb_out,
        **vts_out,
        **ecd_out,
        **icd_out,
        **cr_out,
        **ee_out,
        **vc_out,
        **ce_out,
        "keyframe_refs": [frame["frame_id"] for frame in preproc_out["candidate_keyframes"]],
    }

    # Persist the MCIE claim
    primary_claim_text = (
        primary_claim["text"]
        if primary_claim and primary_claim.get("text")
        else "No explicit claim detected."
    )
    new_claim = Claim(
        claim_id=mcie_out["claim_id"],
        clip_id=clip_id,
        claim_type=mcie_out.get("claim_type"),
        verification_target=mcie_out.get("verification_target"),
        explicit_claims=mcie_out.get("explicit_claims", []),
        implied_claims=mcie_out.get("implied_claims", []),
        mcie_confidence=mcie_out.get("confidence"),
    )
    db.add(new_claim)
    await db.commit()

    # Stage: VPG
    clip.stage = "vpg"
    await db.commit()
    qg_out = await query_generator.run(mcie_out)
    ks_out = await keyframe_selector.run(mcie_out)
    vpg_out = await metadata_attachment.run(mcie_out, qg_out, ks_out)

    # Persist the Verification Package
    new_package = VerificationPackage(
        claim_id=new_claim.claim_id,
        verification_query=vpg_out.get("verification_query"),
        priority_keyframes=vpg_out.get("priority_keyframes"),
        package_json=vpg_out,
    )
    db.add(new_package)
    await db.commit()

    # Find representative keyframe image for multimodal visual inspection
    primary_image_path: str | None = None
    candidate_kfs = preproc_out.get("candidate_keyframes") or []
    if candidate_kfs:
        priority_ids = ks_out.get("priority_keyframes") or []
        for kf in candidate_kfs:
            if kf.get("frame_id") in priority_ids and kf.get("path"):
                primary_image_path = kf["path"]
                break
        if not primary_image_path and candidate_kfs[0].get("path"):
            primary_image_path = candidate_kfs[0]["path"]

    # Stage: Reasoning
    clip.stage = "reasoning"
    await db.commit()
    reasoning_out = await gemini_client.get_verdict(
        vpg_out,
        image_path=primary_image_path,
        use_search=use_search,
        api_key_override=api_key_override,
        model_override=model_override,
    )

    summary_text = reasoning_out.get("summary", "")
    if "Error 503" in summary_text:
        clip.status = "failed"
        clip.stage = "503"
        clip.error_message = "Error 503: Service Unavailable (AI model overloaded)"
    elif "Error 429" in summary_text:
        clip.status = "failed"
        clip.stage = "429"
        clip.error_message = "Error 429: API Quota Exceeded (Please wait 60s)"

    # Determine the best, most descriptive claim text
    reasoning_claim = (reasoning_out.get("claim") or "").strip()
    mcie_claim = primary_claim.get("text") if primary_claim else None

    if reasoning_claim and "no explicit claim detected" not in reasoning_claim.lower():
        final_claim_text = reasoning_claim
    elif mcie_claim and "no explicit claim detected" not in mcie_claim.lower():
        final_claim_text = mcie_claim
    else:
        # Check native UI text / OCR text
        ui_txt = (preproc_out.get("artifacts", {}).get("native_ui_text") or "").strip()
        first_line = ui_txt.split("\n")[0].strip() if ui_txt else ""
        if first_line and 5 <= len(first_line) <= 120:
            final_claim_text = first_line
        else:
            final_claim_text = _clean_claim_text(None, reasoning_out.get("summary"))

    # Save Results
    new_verdict = Verdict(
        clip_id=clip_id,
        package_id=new_package.package_id,
        claim_text=final_claim_text,
        verdict=reasoning_out["verdict"],
        confidence=reasoning_out["confidence"],
        summary=reasoning_out["summary"],
        short_summary=reasoning_out.get("short_summary"),
        detailed_summary=reasoning_out.get("detailed_summary"),
        sources=reasoning_out["sources"]
    )
    db.add(new_verdict)
    if clip.status != "failed":
        clip.status = "completed"
        clip.stage = "completed"
    await db.commit()


async def _update_clip_stage(cid: str, stage_name: str):
    try:
        async with AsyncSessionLocal() as db_inner:
            res = await db_inner.execute(select(Clip).where(Clip.clip_id == cid))
            c = res.scalar_one_or_none()
            if c:
                c.stage = stage_name
                await db_inner.commit()
    except Exception:
        pass


async def process_clip(
    clip_id: str,
    audio_path_override: str | None = None,
    use_search: bool | None = None,
    api_key_override: str | None = None,
    model_override: str | None = None,
):
    try:
        async with AsyncSessionLocal() as db:
            clip_res = await db.execute(select(Clip).where(Clip.clip_id == clip_id))
            clip = clip_res.scalar_one_or_none()
            if not clip:
                return

            clip.stage = "speech"
            clip.error_message = None
            await db.commit()
            preproc_out = await preprocessing_pipeline.run(
                clip.storage_path,
                audio_path_override=audio_path_override,
                on_stage=lambda s: _update_clip_stage(clip_id, s),
            )
            await _execute_verification(
                db,
                clip,
                preproc_out,
                clip_id,
                use_search=use_search,
                api_key_override=api_key_override,
                model_override=model_override,
            )

    except Exception as exc:
        logger.exception("Error processing clip %s", clip_id)
        error_message = f"{type(exc).__name__}: {str(exc)}"[:1000]
        async with AsyncSessionLocal() as db:
            clip_res = await db.execute(select(Clip).where(Clip.clip_id == clip_id))
            clip = clip_res.scalar_one_or_none()
            if clip:
                clip.status = "failed"
                clip.stage = "failed"
                clip.error_message = error_message
                await db.commit()


async def process_capture(
    clip_id: str,
    audio_path: str | None,
    keyframe_paths: list[str],
    native_ui_text: str | None = None,
    use_search: bool | None = None,
    api_key_override: str | None = None,
    model_override: str | None = None,
):
    try:
        async with AsyncSessionLocal() as db:
            clip_res = await db.execute(select(Clip).where(Clip.clip_id == clip_id))
            clip = clip_res.scalar_one_or_none()
            if not clip:
                return

            clip.stage = "speech"
            clip.error_message = None
            await db.commit()

            artifact_dir = DERIVED_DIR / clip_id
            audio_source = Path(audio_path) if audio_path else None
            kf_sources = [Path(p) for p in keyframe_paths]

            preproc_out = await preprocessing_pipeline.run_capture(
                audio_source=audio_source,
                keyframe_sources=kf_sources,
                artifact_dir=artifact_dir,
                native_ui_text=native_ui_text,
                keyframe_interval_sec=2.0,
                on_stage=lambda s: _update_clip_stage(clip_id, s),
            )
            await _execute_verification(
                db,
                clip,
                preproc_out,
                clip_id,
                use_search=use_search,
                api_key_override=api_key_override,
                model_override=model_override,
            )

    except Exception as exc:
        logger.exception("Error processing capture %s", clip_id)
        error_message = f"{type(exc).__name__}: {str(exc)}"[:1000]
        async with AsyncSessionLocal() as db:
            clip_res = await db.execute(select(Clip).where(Clip.clip_id == clip_id))
            clip = clip_res.scalar_one_or_none()
            if clip:
                clip.status = "failed"
                clip.stage = "failed"
                clip.error_message = error_message
                await db.commit()


@router.post("/captures", response_model=ClipUploadResponse, status_code=202)
async def upload_capture(
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(None),
    keyframes: list[UploadFile] = File(...),
    native_ui_text: str | None = Form(None),
    use_search: bool | None = Form(None),
    x_use_search: str | None = Header(None, alias="X-Use-Search"),
    x_gemini_api_key: str | None = Header(None, alias="X-Gemini-Api-Key"),
    x_gemini_model: str | None = Header(None, alias="X-Gemini-Model"),
    db: AsyncSession = Depends(get_db),
):
    eff_search: bool | None = None
    if use_search is not None:
        eff_search = use_search
    elif x_use_search is not None:
        eff_search = x_use_search.strip().lower() in ("true", "1", "yes")

    clip_id = str(uuid.uuid4())
    capture_dir = UPLOADS_DIR / f"{clip_id}_capture"
    capture_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save audio file if present
    saved_audio_path: str | None = None
    if audio and audio.filename:
        audio_name = _safe_filename(audio.filename)
        audio_dest = capture_dir / audio_name
        async with aiofiles.open(audio_dest, "wb") as out_file:
            while chunk := await audio.read(UPLOAD_CHUNK_BYTES):
                await out_file.write(chunk)
        await audio.close()
        saved_audio_path = str(audio_dest)

    # 2. Save keyframe images
    saved_keyframe_paths: list[str] = []
    for idx, kf in enumerate(keyframes, start=1):
        kf_name = f"frame_{idx:02d}.jpg"
        kf_dest = capture_dir / kf_name
        async with aiofiles.open(kf_dest, "wb") as out_file:
            while chunk := await kf.read(UPLOAD_CHUNK_BYTES):
                await out_file.write(chunk)
        await kf.close()
        saved_keyframe_paths.append(str(kf_dest))

    new_clip = Clip(clip_id=clip_id, storage_path=str(capture_dir))
    db.add(new_clip)
    await db.commit()

    background_tasks.add_task(
        process_capture,
        clip_id,
        saved_audio_path,
        saved_keyframe_paths,
        native_ui_text,
        eff_search,
        x_gemini_api_key,
        x_gemini_model,
    )

    return ClipUploadResponse(clip_id=clip_id)


@router.post("/clips", response_model=ClipUploadResponse, status_code=202)
async def upload_clip(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    audio: UploadFile = File(None),
    x_use_search: str | None = Header(None, alias="X-Use-Search"),
    x_gemini_api_key: str | None = Header(None, alias="X-Gemini-Api-Key"),
    x_gemini_model: str | None = Header(None, alias="X-Gemini-Model"),
    db: AsyncSession = Depends(get_db),
):
    eff_search: bool | None = None
    if x_use_search is not None:
        eff_search = x_use_search.strip().lower() in ("true", "1", "yes")

    if file.content_type not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(status_code=415, detail="Only MP4, MOV, and WebM video uploads are supported.")

    clip_id = str(uuid.uuid4())
    safe_filename = _safe_filename(file.filename)
    file_path = UPLOADS_DIR / f"{clip_id}_{safe_filename}"
    
    bytes_written = 0
    try:
        async with aiofiles.open(file_path, "wb") as out_file:
            while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                bytes_written += len(chunk)
                if bytes_written > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Video exceeds the upload size limit.")
                await out_file.write(chunk)
    except Exception:
        file_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    # Save audio if present (e.g. internal audio capture from Android 10+)
    saved_audio_path: str | None = None
    if audio and audio.filename:
        audio_name = _safe_filename(audio.filename)
        audio_dest = UPLOADS_DIR / f"{clip_id}_{audio_name}"
        try:
            async with aiofiles.open(audio_dest, "wb") as out_audio:
                while chunk := await audio.read(UPLOAD_CHUNK_BYTES):
                    await out_audio.write(chunk)
            saved_audio_path = str(audio_dest)
        except Exception:
            audio_dest.unlink(missing_ok=True)
            logger.warning("Failed to save companion audio file for clip %s", clip_id)
        finally:
            await audio.close()

    new_clip = Clip(clip_id=clip_id, storage_path=str(file_path))
    db.add(new_clip)
    await db.commit()

    background_tasks.add_task(
        process_clip,
        clip_id,
        saved_audio_path,
        eff_search,
        x_gemini_api_key,
        x_gemini_model,
    )

    return ClipUploadResponse(clip_id=clip_id)

@router.get("/clips/{clip_id}/status", response_model=ClipStatusResponse)
async def get_clip_status(clip_id: str, db: AsyncSession = Depends(get_db)):
    res = await db.execute(select(Clip).where(Clip.clip_id == clip_id))
    clip = res.scalar_one_or_none()
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")
    
    return ClipStatusResponse(
        clip_id=clip.clip_id,
        status=clip.status,
        stage=clip.stage,
        error_message=clip.error_message,
    )

@router.get("/clips/{clip_id}/verdict", response_model=VerdictResponse)
async def get_clip_verdict(clip_id: str, db: AsyncSession = Depends(get_db)):
    res = await db.execute(select(Verdict).where(Verdict.clip_id == clip_id))
    verdicts = res.scalars().all()
    if not verdicts:
        raise HTTPException(status_code=404, detail="Verdict not found")
    
    claims = []
    for v in verdicts:
        parsed_sources = []
        for s in (v.sources or []):
            if isinstance(s, dict):
                parsed_sources.append(Source(
                    name=str(s.get("name") or s.get("title") or "Source"),
                    url=str(s.get("url") or s.get("uri") or "")
                ))
        summary_text = v.summary or ""
        short_summary = v.short_summary
        if not short_summary and summary_text:
            parts = re.split(r'(?<=[.!?])\s+', summary_text.strip())
            short_summary = " ".join(parts[:2]) if len(parts) > 2 else summary_text

        claims.append(ClaimVerdict(
            claim_text=_clean_claim_text(v.claim_text, summary_text),
            verdict=v.verdict,
            confidence=int(v.confidence) if v.confidence is not None else 0,
            summary=summary_text,
            short_summary=short_summary or summary_text,
            detailed_summary=v.detailed_summary or summary_text,
            sources=parsed_sources
        ))
    return VerdictResponse(clip_id=clip_id, claims=claims)

@router.get("/history", response_model=HistoryResponse)
async def get_history(
    limit: int = Query(default=1000, ge=1, le=10000),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    total = (await db.execute(select(func.count()).select_from(Verdict))).scalar_one()
    res = await db.execute(
        select(Verdict).order_by(Verdict.generated_at.desc()).offset(offset).limit(limit)
    )
    verdicts = res.scalars().all()
    
    results = []
    for v in verdicts:
        raw_sources = v.sources
        if isinstance(raw_sources, str):
            try:
                raw_sources = json.loads(raw_sources)
            except Exception:
                raw_sources = []
        parsed_sources = []
        for s in (raw_sources or []):
            if isinstance(s, dict):
                parsed_sources.append(Source(
                    name=str(s.get("name") or s.get("title") or "Source"),
                    url=str(s.get("url") or s.get("uri") or "")
                ))

        summary_text = v.summary or ""
        short_summary = v.short_summary
        if not short_summary and summary_text:
            parts = re.split(r'(?<=[.!?])\s+', summary_text.strip())
            short_summary = " ".join(parts[:2]) if len(parts) > 2 else summary_text

        results.append(HistoryItem(
            clip_id=v.clip_id,
            verdict=v.verdict,
            generated_at=(v.generated_at.replace(tzinfo=timezone.utc).isoformat() if v.generated_at and v.generated_at.tzinfo is None else (v.generated_at.isoformat() if v.generated_at else "")),
            claim_text=_clean_claim_text(v.claim_text, summary_text),
            confidence=int(v.confidence) if v.confidence is not None else 0,
            summary=summary_text,
            short_summary=short_summary or summary_text,
            detailed_summary=v.detailed_summary or summary_text,
            sources=parsed_sources
        ))
    return HistoryResponse(total=total, results=results)