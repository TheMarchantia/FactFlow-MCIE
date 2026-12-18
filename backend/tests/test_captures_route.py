from __future__ import annotations

import asyncio
import io
import pytest
from httpx import AsyncClient, ASGITransport
from PIL import Image

from app.main import app
from app.db.session import init_db


@pytest.mark.asyncio
async def test_upload_captures_endpoint(tmp_path):
    await init_db()

    # Create dummy image
    img = Image.new("RGB", (100, 100), color="blue")
    img_bytes = io.BytesIO()
    img.save(img_bytes, format="JPEG")
    img_bytes.seek(0)

    # Create dummy audio bytes
    audio_bytes = io.BytesIO(b"RIFFdummywavebytes")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        files = [
            ("keyframes", ("frame_01.jpg", img_bytes.getvalue(), "image/jpeg")),
            ("keyframes", ("frame_02.jpg", img_bytes.getvalue(), "image/jpeg")),
        ]
        # Include audio
        data = {"native_ui_text": "Sample Reel Caption"}
        
        response = await client.post(
            "/api/v1/captures",
            data=data,
            files=files,
        )

        assert response.status_code == 202
        resp_json = response.json()
        assert "clip_id" in resp_json
        clip_id = resp_json["clip_id"]

        # Check status endpoint
        status_resp = await client.get(f"/api/v1/clips/{clip_id}/status")
        assert status_resp.status_code == 200
