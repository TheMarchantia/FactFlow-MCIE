import pytest
from app.mcie import context_builder


@pytest.mark.asyncio
async def test_context_builder_stitches_overlapping_subtitles():
    ta_out = {
        "aligned_timeline": [
            {
                "type": "ocr",
                "timestamp": 0.5,
                "text": "A massive earthquake hit",
                "bbox": [100.0, 800.0, 900.0, 900.0],
            },
            {
                "type": "ocr",
                "timestamp": 1.3,
                "text": "earthquake hit Tokyo yesterday",
                "bbox": [100.0, 800.0, 900.0, 900.0],
            },
        ]
    }
    result = await context_builder.run(ta_out)
    units = result["context_units"]
    assert len(units) > 0
    unit = units[0]
    assert any("A massive earthquake hit Tokyo yesterday" in seg for seg in unit["ocr_segments"])


@pytest.mark.asyncio
async def test_context_builder_stitches_progressive_subtitles():
    ta_out = {
        "aligned_timeline": [
            {
                "type": "ocr",
                "timestamp": 0.5,
                "text": "Scientists discover",
                "bbox": [100.0, 800.0, 900.0, 900.0],
            },
            {
                "type": "ocr",
                "timestamp": 1.0,
                "text": "Scientists discover new",
                "bbox": [100.0, 800.0, 900.0, 900.0],
            },
            {
                "type": "ocr",
                "timestamp": 1.5,
                "text": "Scientists discover new planet",
                "bbox": [100.0, 800.0, 900.0, 900.0],
            },
        ]
    }
    result = await context_builder.run(ta_out)
    units = result["context_units"]
    assert len(units) > 0
    unit = units[0]
    assert "Scientists discover new planet" in unit["ocr_segments"]
    assert "Scientists discover" not in unit["ocr_segments"]


@pytest.mark.asyncio
async def test_context_builder_filters_ui_noise():
    ta_out = {
        "aligned_timeline": [
            {"type": "ocr", "timestamp": 0.2, "text": "Subscribe"},
            {"type": "ocr", "timestamp": 0.4, "text": "1.5M likes"},
            {"type": "ocr", "timestamp": 0.6, "text": "Flood in Mumbai today"},
            {"type": "ocr", "timestamp": 0.8, "text": "Share"},
            {"type": "ocr", "timestamp": 1.0, "text": "remix"},
        ]
    }
    result = await context_builder.run(ta_out)
    units = result["context_units"]
    assert len(units) > 0
    unit = units[0]
    assert "Flood in Mumbai today" in unit["ocr_segments"]
    assert "Subscribe" not in unit["ocr_segments"]
    assert "1.5M likes" not in unit["ocr_segments"]
    assert "Share" not in unit["ocr_segments"]
    assert "remix" not in unit["ocr_segments"]


@pytest.mark.asyncio
async def test_context_builder_joins_karaoke_fragments():
    ta_out = {
        "aligned_timeline": [
            {"type": "ocr", "timestamp": 0.5, "text": "Massive", "bbox": [100.0, 800.0, 900.0, 900.0]},
            {"type": "ocr", "timestamp": 0.9, "text": "storm", "bbox": [100.0, 800.0, 900.0, 900.0]},
            {"type": "ocr", "timestamp": 1.3, "text": "hits", "bbox": [100.0, 800.0, 900.0, 900.0]},
            {"type": "ocr", "timestamp": 1.7, "text": "Florida", "bbox": [100.0, 800.0, 900.0, 900.0]},
        ]
    }
    result = await context_builder.run(ta_out)
    units = result["context_units"]
    assert len(units) > 0
    unit = units[0]
    assert any("Massive storm hits Florida" in seg for seg in unit["ocr_segments"])
