import pytest
from app.mcie import explicit_claim_detector, claim_ranker, entity_extraction, verification_target_selector
from app.vpg import query_generator


@pytest.mark.asyncio
async def test_explicit_claim_detector_expanded_categories():
    # 1. Tech & Corporate
    cb_tech = {
        "context_units": [
            {
                "speech_segments": ["Elon Musk bought McDonald's for 50 billion dollars today."],
                "ocr_segments": [],
            }
        ]
    }
    ecd_tech = await explicit_claim_detector.run(cb_tech, {})
    assert len(ecd_tech["explicit_claims"]) >= 1
    assert "50 billion dollars" in ecd_tech["explicit_claims"][0]["text"]

    # 2. Health & Medical
    cb_health = {
        "context_units": [
            {
                "speech_segments": ["Scientists found that lemon water cures cancer."],
                "ocr_segments": [],
            }
        ]
    }
    ecd_health = await explicit_claim_detector.run(cb_health, {})
    assert len(ecd_health["explicit_claims"]) >= 1
    assert "cures cancer" in ecd_health["explicit_claims"][0]["text"]


@pytest.mark.asyncio
async def test_claim_ranker_prefers_clean_implied_claim_over_noisy_ocr():
    ecd_out = {
        "explicit_claims": [
            {
                "text": "11:34 00:04 Google D REC GOLD -0.78% Dhavarpada Sur 0% 152,235 92 6: O105AQI 4:59 Zombies Raid the Widows' Hideout Marvel Zombies | Official Clip Marvel Entertainment  YouTube  4d indiantelevision.com Apple replaces glitchy iPhone 18 Pro Max",
                "source": "ocr",
                "confidence": 0.8,
            }
        ]
    }
    icd_out = {
        "implied_claims": [
            {
                "text": "Apple has released or replaced a glitchy iPhone 18 Pro Max.",
                "source": "implied",
            }
        ]
    }

    ranked = await claim_ranker.run(ecd_out, icd_out)
    primary = ranked["primary_claim"]
    assert primary is not None
    # The clean implied claim must be selected as primary over the noisy raw OCR string
    assert primary["text"] == "Apple has released or replaced a glitchy iPhone 18 Pro Max."
    assert primary["source"] == "implied"


@pytest.mark.asyncio
async def test_entity_extraction_ignores_status_clock_and_scrubber():
    ecd_out = {
        "explicit_claims": [
            {
                "text": "At 11:34 the company reported 50 billion dollars in revenue with a 4:59 video in 1080p.",
                "source": "ocr",
            }
        ]
    }
    icd_out = {"implied_claims": []}
    primary = {"text": "At 11:34 the company reported 50 billion dollars in revenue with a 4:59 video in 1080p."}

    ee_out = await entity_extraction.run(ecd_out, icd_out, primary_claim=primary)
    numbers = ee_out["entities"]["numbers"]
    # 50 billion or 50 billion dollars should be extracted
    assert any("50 billion" in n for n in numbers)
    # Clock numbers like 11, 34, 4, 59, 1080 should NOT be in numbers
    assert "11" not in numbers
    assert "34" not in numbers
    assert "59" not in numbers
    assert "1080" not in numbers


@pytest.mark.asyncio
async def test_query_generator_always_embeds_claim_text():
    mcie_out = {
        "claim_type": "event_claim",
        "verification_target": "date_of_event",
        "primary_claim": {"text": "Apple released the iPhone 18 Pro Max today."},
        "explicit_claims": [],
        "implied_claims": [],
        "entities": {
            "event": None,
            "location": None,
            "date": {"resolved": "2026-10-04", "value": "today"},
        },
        "visual_context": "A smartphone promo video.",
    }

    query = await query_generator.run(mcie_out)
    # The query must contain the actual claim statement
    assert "Apple released the iPhone 18 Pro Max today." in query
    # Must never output generic placeholder without claim
    assert "the claimed event" not in query
