"""
Reasoning Provider — Gemini Client (Section 8, "External Reasoning Provider").

Sends the Verification Package assembled by VPG to Google's Gemini model
via the REST API with Google Search grounding enabled, then parses the
structured verdict response.

Uses httpx (already a project dependency) to call the Gemini REST API
directly, avoiding the protobuf version conflict between the
google-generativeai SDK and PaddlePaddle.

Configuration (environment variables):
    GEMINI_API_KEY            — required; without it every clip gets INCONCLUSIVE
    FACTFLOW_GEMINI_MODEL     — model name (default: gemini-2.0-flash)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("FACTFLOW_GEMINI_MODEL", "gemini-flash-lite-latest")

_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_VALID_VERDICTS = frozenset({"TRUE", "FALSE", "MISLEADING", "INCONCLUSIVE"})
_MAX_ATTEMPTS = 2
_TIMEOUT_SECONDS = 60

# ── system instruction ───────────────────────────────────────────────

_SYSTEM_INSTRUCTION = """\
You are FactFlow's multimodal reasoning engine. Your purpose is to verify claims extracted from video keyframes, on-screen text (OCR), speech transcripts, and social media posts by conducting rigorous factual cross-referencing.

You will receive a Verification Package containing:
- Natural-language verification query
- Extracted explicit or implied claims
- On-screen text (OCR) and speech transcripts
- Detected entities and visual scene descriptions
- (Optional) An accompanying high-resolution keyframe image from the clip

Respond with ONLY a valid, single JSON object — no markdown fences, no commentary outside the JSON — matching this exact schema:

{
    "claim": "<concise, objective 1-sentence statement of the specific claim being verified (e.g. 'Tara Powertech is offering PM Surya Ghar Solar Scheme with a mandatory Rs 500 bond paper for applicants')>",
    "verdict": "TRUE" | "FALSE" | "MISLEADING" | "INCONCLUSIVE",
    "confidence": <integer 0-100>,
    "short_summary": "<concise 2-sentence summary for the quick preview card. Sentence 1 states the verdict and primary finding. Sentence 2 clarifies the underlying fact.>",
    "detailed_summary": "<thorough 1-2 paragraph explanation providing context, official evidence or guidelines, why the claim deviates from reality (if false/misleading), and specific verification advice for citizens/viewers.>",
    "summary": "<2-3 sentence overview combining the short summary and key evidence>",
    "sources": [{"name": "<credible source/publisher name>", "url": "<verifiable URL>"}]
}

Verdict Definitions & Classification Rules:
  TRUE          — The claim is factually accurate, verified by official records, government portals, or authoritative reporting.
  FALSE         — The claim is demonstrably false, fabricated, forged, or scientifically/historically refuted.
  MISLEADING    — The content contains an element of truth or a genuine program/event, but is presented with deceptive context, outdated dates, incorrect location, or unauthorized private third-party fees/schemes co-opting government initiatives.
  INCONCLUSIVE  — Insufficient public evidence exists to confirm or refute, or the content is subjective opinion/humor/creative performance without checkable empirical assertions.

Special Guidelines:
1. Multilingual & Indian Social Media Context:
   - On-screen text may be in Indian regional languages (Hindi, Marathi, Gujarati, etc.) or phonetically transliterated into English. OCR may occasionally misrecognize non-Latin characters (e.g. 'इलेक्ट्रिसिटी' scanned as garbled Latin). Cross-examine the visual image, keywords, and context to deduce the authentic intended assertion rather than quoting OCR noise.
2. Government Schemes & Vendor Exploitation:
   - For public initiatives (e.g. PM Surya Ghar, Aadhaar, DBT, loan waivers), distinguish between official government policy and private agencies attempting to charge unauthorized fees, bond papers, or brokerage. If a real scheme is used by unauthorized vendors, classify as MISLEADING and warn the user.
3. Clean Claim Field:
   - "claim" must be an objective, specific statement of the core proposition. Never output 'No explicit claim detected' or empty strings. If the video is purely mundane or ambient, describe what is shown (e.g. 'Video depicts personal vlog footage without checkable news claims').
4. Sources:
   - Provide 1 to 5 reputable primary sources (official government domains .gov.in, news agencies, established fact-checkers like PIB Fact Check, AltNews, BoomLive, Reuters, BBC). If offline, cite official institutional references.
"""

_INCONCLUSIVE_FALLBACK: Dict[str, Any] = {
    "claim": "Claim under verification",
    "verdict": "INCONCLUSIVE",
    "confidence": 0,
    "summary": "The reasoning provider could not produce a verdict.",
    "short_summary": "The reasoning provider could not produce a verdict.",
    "detailed_summary": "The reasoning provider was unable to verify the claim with sufficient evidence from online sources.",
    "sources": [],
}


# ── prompt construction ──────────────────────────────────────────────

def _build_user_prompt(vp: Dict[str, Any]) -> str:
    """Assemble a structured prompt from the Verification Package fields."""
    sections: List[str] = []

    query = vp.get("verification_query", "")
    if query:
        sections.append(f"VERIFICATION QUERY:\n{query}")

    explicit = vp.get("explicit_claims") or []
    if explicit:
        lines = "\n".join(f"  - {c}" for c in explicit)
        sections.append(f"EXPLICIT CLAIMS:\n{lines}")

    implied = vp.get("implied_claims") or []
    if implied:
        imp_texts = [c["text"] if isinstance(c, dict) else str(c) for c in implied]
        lines = "\n".join(f"  - {c}" for c in imp_texts)
        sections.append(f"EXTRACTED / IMPLIED CLAIMS:\n{lines}")

    entities = vp.get("entities") or {}
    ent_lines: List[str] = []
    for key in ("event", "location", "date"):
        val = entities.get(key)
        if val:
            ent_lines.append(f"  {key.title()}: {val}")
    if ent_lines:
        sections.append("ENTITIES:\n" + "\n".join(ent_lines))

    for label, field in [
        ("VISUAL SCENE DESCRIPTION", "scene_summary"),
        ("ON-SCREEN TEXT (OCR)", "ocr_text"),
        ("SPEECH TRANSCRIPT", "speech_transcript"),
    ]:
        value = vp.get(field)
        if value:
            sections.append(f"{label}:\n{value}")

    ct = vp.get("claim_type")
    vt = vp.get("verification_target")
    if ct:
        sections.append(f"CLAIM TYPE: {ct}")
    if vt:
        sections.append(f"VERIFICATION TARGET: {vt}")

    return "\n\n".join(sections)


# ── response parsing ─────────────────────────────────────────────────

def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Best-effort extraction of a JSON verdict from Gemini's response text."""
    # 1. Direct parse
    try:
        obj = json.loads(text.strip())
        if isinstance(obj, dict) and "verdict" in obj:
            return obj
    except json.JSONDecodeError:
        pass

    # 2. Markdown code fences (```json ... ``` or ``` ... ```)
    for pattern in (r"```json\s*\n(.*?)\n\s*```", r"```\s*\n(.*?)\n\s*```"):
        m = re.search(pattern, text, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(1))
                if isinstance(obj, dict) and "verdict" in obj:
                    return obj
            except json.JSONDecodeError:
                pass

    # 3. Greedy brace match around the "verdict" key
    m = re.search(r"\{.*\"verdict\".*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    return None


import base64
from pathlib import Path


def _load_image_base64(image_path: Optional[str]) -> Optional[str]:
    if not image_path:
        return None
    try:
        p = Path(image_path).expanduser().resolve()
        if p.is_file() and p.stat().st_size > 0:
            return base64.b64encode(p.read_bytes()).decode("utf-8")
    except Exception as e:
        logger.warning("Could not read image %s: %s", image_path, e)
    return None


def _normalise(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalise a parsed verdict dict to the Section 8.3 schema."""
    claim = str(raw.get("claim", "")).strip()

    verdict = str(raw.get("verdict", "")).upper().strip()
    if verdict not in _VALID_VERDICTS:
        verdict = "INCONCLUSIVE"

    try:
        confidence = int(float(raw.get("confidence", 50)))
        confidence = max(0, min(100, confidence))
    except (TypeError, ValueError):
        confidence = 50

    summary = str(raw.get("summary", "")).strip()
    short_summary = str(raw.get("short_summary", "")).strip()
    detailed_summary = str(raw.get("detailed_summary", "")).strip()

    if not summary:
        summary = short_summary or detailed_summary or "No summary available."
    if not short_summary:
        sentences = re.split(r'(?<=[.!?])\s+', summary)
        short_summary = " ".join(sentences[:3]) if sentences else summary
    if not detailed_summary:
        detailed_summary = summary

    sources: List[Dict[str, str]] = []
    for s in (raw.get("sources") or [])[:5]:
        if isinstance(s, dict):
            name = s.get("name") or s.get("title") or s.get("source") or s.get("site") or "Source"
            url = s.get("url") or s.get("uri") or s.get("link") or ""
            if url:
                sources.append({"name": str(name).strip(), "url": str(url).strip()})

    return {
        "claim": claim,
        "verdict": verdict,
        "confidence": confidence,
        "summary": summary,
        "short_summary": short_summary,
        "detailed_summary": detailed_summary,
        "sources": sources,
    }


# ── Gemini REST API call ─────────────────────────────────────────────

def _build_request_body(
    prompt: str,
    image_b64: Optional[str] = None,
    use_search: bool = False,
) -> Dict[str, Any]:
    """Build the Gemini REST API generateContent request body."""
    user_parts: List[Dict[str, Any]] = [{"text": prompt}]
    if image_b64:
        user_parts.append({
            "inlineData": {
                "mimeType": "image/jpeg",
                "data": image_b64,
            }
        })

    body: Dict[str, Any] = {
        "systemInstruction": {
            "parts": [{"text": _SYSTEM_INSTRUCTION}],
        },
        "contents": [
            {
                "role": "user",
                "parts": user_parts,
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 4096,
            "responseMimeType": "application/json",
        },
    }

    if use_search:
        body["tools"] = [{
            "googleSearchRetrieval": {
                "dynamicRetrievalConfig": {
                    "mode": "MODE_DYNAMIC",
                    "dynamicThreshold": 0.5
                }
            }
        }]

    return body


def _extract_response_text(response_json: Dict[str, Any]) -> str:
    """Pull the model's text from the REST API response."""
    try:
        candidates = response_json.get("candidates", [])
        if not candidates:
            return ""
        candidate = candidates[0]
        if candidate.get("finishReason") == "MALFORMED_FUNCTION_CALL":
            logger.warning("Gemini finished with MALFORMED_FUNCTION_CALL.")
            return ""
        parts = candidate.get("content", {}).get("parts", [])
        return "".join(part.get("text", "") for part in parts)
    except (IndexError, KeyError, TypeError):
        return ""


async def _call_gemini(
    prompt: str,
    image_b64: Optional[str] = None,
    use_search: bool = False,
    api_key_override: Optional[str] = None,
    model_override: Optional[str] = None,
) -> str:
    """
    Call the Gemini REST API via httpx.
    """
    import httpx
    import os

    api_key = (api_key_override or "").strip() or GEMINI_API_KEY or os.getenv("GEMINI_API_KEY", "")
    model = (model_override or "").strip() or os.getenv("FACTFLOW_GEMINI_MODEL", GEMINI_MODEL)
    url = f"{_API_BASE}/{model}:generateContent"
    params = {"key": api_key}
    headers = {"Content-Type": "application/json"}

    async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
        if use_search:
            logger.info("Calling Gemini (%s) WITH Google Search Grounding enabled.", model)
        else:
            logger.debug("Calling Gemini (%s) with plain generation (no search grounding).", model)
        body = _build_request_body(prompt, image_b64=image_b64, use_search=use_search)
        response = await client.post(url, params=params, headers=headers, json=body)
        
        if response.status_code != 200:
            error_detail = response.text[:500]
            logger.error("Gemini API returned HTTP %d: %s", response.status_code, error_detail)
            raise RuntimeError(f"Gemini API HTTP {response.status_code}: {error_detail}")

        text = _extract_response_text(response.json())
        return text


# ── main entry point ─────────────────────────────────────────────────

async def get_verdict(
    verification_package: Dict[str, Any],
    image_path: Optional[str] = None,
    use_search: Optional[bool] = None,
    api_key_override: Optional[str] = None,
    model_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Send the Verification Package to Gemini (Section 8) and return a
    normalised verdict dict.

    Falls back to INCONCLUSIVE when the API key is not set, the model is
    unreachable, or the response cannot be parsed after retries.
    """
    import os
    api_key = (api_key_override or "").strip() or GEMINI_API_KEY or os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        logger.warning("GEMINI_API_KEY is not set — returning INCONCLUSIVE.")
        return {
            **_INCONCLUSIVE_FALLBACK,
            "summary": (
                "GEMINI_API_KEY is not configured. Set your API key in the app Settings "
                "or backend .env to enable real fact-checking."
            ),
        }

    if use_search is None:
        use_search = os.getenv("FACTFLOW_USE_SEARCH", "false").lower() in ("true", "1", "yes")

    image_b64 = _load_image_base64(image_path)
    if not image_b64:
        keyframe_paths = verification_package.get("priority_keyframe_paths") or []
        if keyframe_paths:
            image_b64 = _load_image_base64(keyframe_paths[0])

    user_prompt = _build_user_prompt(verification_package)

    for attempt in range(1, _MAX_ATTEMPTS + 1):
        prompt = user_prompt
        if attempt > 1:
            prompt += (
                "\n\nIMPORTANT: Your previous response was not valid JSON. "
                "Respond with ONLY a raw JSON object, nothing else."
            )

        try:
            text = await _call_gemini(
                prompt,
                image_b64=image_b64,
                use_search=use_search,
                api_key_override=api_key_override,
                model_override=model_override,
            )
        except Exception as exc:
            err_str = str(exc)
            logger.warning("Gemini API call failed (attempt %d): %s", attempt, err_str)

            # 1. Check for HTTP 503 (Service Unavailable / Overloaded)
            if "503" in err_str or "UNAVAILABLE" in err_str or "service unavailable" in err_str.lower():
                logger.error("Gemini service unavailable (HTTP 503): %s", err_str)
                return {
                    **_INCONCLUSIVE_FALLBACK,
                    "summary": "Error 503: Service Unavailable. The AI model is temporarily overloaded. Please retry in a few moments.",
                }

            # 2. Check for HTTP 429 (Quota Exceeded / Rate Limit)
            if use_search and ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "quota" in err_str.lower()):
                logger.warning(
                    "Search quota exceeded (HTTP 429). Automatically falling back to "
                    "offline model reasoning (use_search=False)..."
                )
                use_search = False
                try:
                    text = await _call_gemini(
                        prompt,
                        image_b64=image_b64,
                        use_search=False,
                        api_key_override=api_key_override,
                        model_override=model_override,
                    )
                except Exception as fb_exc:
                    fb_str = str(fb_exc)
                    logger.error("Offline fallback call also failed: %s", fb_str)
                    if "503" in fb_str or "UNAVAILABLE" in fb_str:
                        return {
                            **_INCONCLUSIVE_FALLBACK,
                            "summary": "Error 503: Service Unavailable. The AI model is temporarily overloaded.",
                        }
                    if "429" in fb_str or "RESOURCE_EXHAUSTED" in fb_str:
                        return {
                            **_INCONCLUSIVE_FALLBACK,
                            "summary": "Error 429: Gemini API quota exceeded. Please wait 60 seconds.",
                        }
                    continue
            else:
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    return {
                        **_INCONCLUSIVE_FALLBACK,
                        "summary": "Error 429: Gemini API quota exceeded. Please wait 60 seconds.",
                    }
                continue

        if not text:
            logger.warning("Gemini returned empty response (attempt %d).", attempt)
            continue

        parsed = _extract_json(text)
        if parsed is None:
            logger.warning(
                "Could not parse Gemini response (attempt %d): %.500s",
                attempt, text,
            )
            continue

        result = _normalise(parsed)
        return result

    logger.error(
        "All %d Gemini attempts failed — returning INCONCLUSIVE.",
        _MAX_ATTEMPTS,
    )
    return _INCONCLUSIVE_FALLBACK
