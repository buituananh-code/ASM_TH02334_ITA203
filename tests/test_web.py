"""Integration tests for Server-Side Rendered (SSR) Jinja2 web pages."""

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_web_pages_render_and_create_order(client: AsyncClient):
    res = await client.get("/")
    assert res.status_code == 200
    assert "Quản lý Đơn hàng" in res.text

    create_res = await client.post(
        "/orders/create",
        data={
            "customer_name": "Trần Thị Bình",
            "product_description": "Đơn hàng thông thường mua màn hình máy tính giao tiêu chuẩn trong 3 ngày",
            "priority": "Auto",
            "status": "Pending",
        },
        follow_redirects=False,
    )
    assert create_res.status_code == 303

    home = await client.get("/")
    assert "Trần Thị Bình" in home.text

    logs_page = await client.get("/logs")
    assert logs_page.status_code == 200
    assert "OrderLogs" in logs_page.text

    arch_page = await client.get("/architecture")
    assert arch_page.status_code == 200
    assert "Scikit-learn" in arch_page.text


def test_vercel_entrypoint_exports_fastapi_app():
    from api.index import app as vercel_app
    from app.main import app as main_app

    assert vercel_app is main_app

