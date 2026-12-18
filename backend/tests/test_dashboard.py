from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from app.api.dashboard import _resolve_keyframe_path
from app.main import app


def test_resolve_keyframe_path_traversal_guard() -> None:
    # Directory traversal attempts should return None
    assert _resolve_keyframe_path("dummy_clip", "../secret.txt") is None
    assert _resolve_keyframe_path("dummy_clip", "..") is None
    assert _resolve_keyframe_path("dummy_clip", ".") is None


@pytest.mark.asyncio
async def test_dashboard_page_serves_html() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/dashboard")
        assert response.status_code == 200
        assert "text/html" in response.headers.get("content-type", "")
        assert "FactFlow" in response.text
        assert "MCIE" in response.text
        assert "ARCHITECTURAL" in response.text


@pytest.mark.asyncio
async def test_dashboard_stats_endpoint() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/dashboard/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_clips" in data
        assert "verdicts" in data
        assert "TRUE" in data["verdicts"]
        assert "FALSE" in data["verdicts"]


@pytest.mark.asyncio
async def test_dashboard_live_endpoint() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/dashboard/live")
        assert response.status_code == 200
        data = response.json()
        assert "recent" in data
        assert isinstance(data["recent"], list)
