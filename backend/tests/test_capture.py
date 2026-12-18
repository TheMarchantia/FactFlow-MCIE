from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path
import pytest
from PIL import Image

from app.preprocessing.pipeline import run_capture


@pytest.fixture
def capture_fixtures(tmp_path: Path) -> tuple[Path, list[Path]]:
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg is required for capture tests")

    # Generate 1-second sine wave audio
    audio_file = tmp_path / "audio.m4a"
    subprocess.run([
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=16000:duration=2.0",
        "-c:a", "aac", str(audio_file)
    ], check=True, capture_output=True)

    # Generate 3 dummy keyframes
    keyframes = []
    for i in range(3):
        kf_path = tmp_path / f"test_frame_{i}.jpg"
        img = Image.new("RGB", (200, 200), color=(50 * i, 100, 150))
        img.save(kf_path, "JPEG")
        keyframes.append(kf_path)

    return audio_file, keyframes


@pytest.mark.asyncio
async def test_run_capture_processes_keyframes_and_audio(capture_fixtures: tuple[Path, list[Path]], tmp_path: Path):
    audio_file, keyframes = capture_fixtures
    artifact_dir = tmp_path / "derived_capture"

    try:
        from app.preprocessing.ocr import _load_engine
        _load_engine()
    except Exception as exc:
        pytest.skip(f"PaddleOCR engine unavailable in this environment: {exc}")

    result = await run_capture(
        audio_source=audio_file,
        keyframe_sources=keyframes,
        artifact_dir=artifact_dir,
        native_ui_text="Breaking News: Verification Test",
        keyframe_interval_sec=2.0,
    )

    assert isinstance(result["transcript"], list)
    assert isinstance(result["ocr_segments"], list)
    assert len(result["candidate_keyframes"]) == 3

    # Verify timestamps: 0.0, 2.0, 4.0
    expected_ts = [0.0, 2.0, 4.0]
    actual_ts = [frame["timestamp"] for frame in result["candidate_keyframes"]]
    assert actual_ts == expected_ts

    # Verify native UI text was stored in artifacts
    assert result["artifacts"]["native_ui_text"] == "Breaking News: Verification Test"

    # Verify duration
    assert result["artifacts"]["duration_sec"] >= 4.0
    assert result["artifacts"]["audio_path"] is not None
