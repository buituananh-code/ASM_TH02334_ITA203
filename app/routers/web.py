"""Server-side rendered (SSR) Web UI router using Jinja2 templates."""

from pathlib import Path
from urllib.parse import quote_plus

from fastapi import APIRouter, BackgroundTasks, Depends, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.database import check_db_health, get_db
from app.schemas import OrderCreate, OrderStatusEnum, OrderUpdate, PriorityEnum
from app.services import order_service
from app.services.llm_service import draft_high_priority_email
from app.services.ml_service import get_ml_service

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter(tags=["Web UI (SSR)"])


@router.get("/", response_class=HTMLResponse)
async def dashboard(
    request: Request,
    priority: str | None = None,
    status: str | None = None,
    search: str | None = None,
    msg: str | None = None,
    err: str | None = None,
    db: AsyncSession = Depends(get_db),
) -> HTMLResponse:
    orders = await order_service.list_orders(db, priority=priority, status=status, search=search)
    stats = await order_service.get_order_stats(db)
    metrics = get_ml_service().get_metrics()

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "active_page": "dashboard",
            "orders": orders,
            "stats": stats,
            "filter_priority": priority or "",
            "filter_status": status or "",
            "search": search or "",
            "msg": msg,
            "err": err,
            "selected_model": metrics.get("selected_model", "ML Pipeline (.pkl)"),
        },
    )


@router.post("/orders/create")
async def web_create_order(
    background_tasks: BackgroundTasks,
    customer_name: str = Form(...),
    product_description: str = Form(...),
    priority: str = Form("Auto"),
    status: str = Form("Pending"),
    db: AsyncSession = Depends(get_db),
) -> RedirectResponse:
    try:
        parsed_priority = None if priority == "Auto" else PriorityEnum(priority)
        parsed_status = OrderStatusEnum(status)
        payload = OrderCreate(
            customer_name=customer_name,
            product_description=product_description,
            priority=parsed_priority,
            status=parsed_status,
        )
    except Exception as exc:
        return RedirectResponse(url=f"/?err={quote_plus(str(exc))}", status_code=303)

    order = await order_service.create_order(db, payload)
    notice = f"Đã tạo đơn #{order.order_id} — Priority: {order.priority}"
    if order.priority == "High":
        background_tasks.add_task(draft_high_priority_email, order.order_id)
        notice += " (Đang chạy BackgroundTasks soạn email OpenAI vào OrderLogs)"

    return RedirectResponse(url=f"/?msg={quote_plus(notice)}", status_code=303)


@router.post("/orders/{order_id}/update")
async def web_update_order(
    order_id: int,
    background_tasks: BackgroundTasks,
    priority: str = Form(...),
    status: str = Form(...),
    db: AsyncSession = Depends(get_db),
) -> RedirectResponse:
    order = await order_service.get_order(db, order_id)
    if not order:
        return RedirectResponse(url="/?err=Kh%C3%B4ng+t%C3%ACm+th%E1%BA%A5y+%C4%91%C6%A1n+h%C3%A0ng", status_code=303)

    payload = OrderUpdate(priority=PriorityEnum(priority), status=OrderStatusEnum(status))
    updated, escalated = await order_service.update_order(db, order, payload)
    notice = f"Đã cập nhật đơn #{updated.order_id} ({updated.priority} / {updated.status})"
    if escalated:
        background_tasks.add_task(draft_high_priority_email, updated.order_id)
        notice += " — Đã kích hoạt OpenAI BackgroundTasks soạn email!"

    return RedirectResponse(url=f"/?msg={quote_plus(notice)}", status_code=303)


@router.post("/orders/{order_id}/delete")
async def web_delete_order(order_id: int, db: AsyncSession = Depends(get_db)) -> RedirectResponse:
    order = await order_service.get_order(db, order_id)
    if not order:
        return RedirectResponse(url="/?err=Kh%C3%B4ng+t%C3%ACm+th%E1%BA%A5y+%C4%91%C6%A1n+h%C3%A0ng", status_code=303)

    await order_service.delete_order(db, order)
    return RedirectResponse(url=f"/?msg={quote_plus(f'Đã xóa đơn #{order_id}')}", status_code=303)


@router.post("/orders/{order_id}/generate-email")
async def web_generate_email(
    order_id: int,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
) -> RedirectResponse:
    order = await order_service.get_order(db, order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")

    if order.priority != "High":
        return RedirectResponse(
            url=f"/orders/{order_id}?err={quote_plus('Chỉ đơn hàng Priority High mới tự động soạn email OpenAI.')}",
            status_code=303,
        )

    background_tasks.add_task(draft_high_priority_email, order.order_id)
    return RedirectResponse(
        url=f"/orders/{order_id}?msg={quote_plus('Đã đưa tác vụ soạn email OpenAI vào hàng đợi BackgroundTasks!')}",
        status_code=303,
    )


@router.get("/orders/{order_id}", response_class=HTMLResponse)
async def order_detail(
    request: Request,
    order_id: int,
    msg: str | None = None,
    err: str | None = None,
    db: AsyncSession = Depends(get_db),
) -> HTMLResponse:
    order = await order_service.get_order(db, order_id, with_logs=True)
    if not order:
        raise HTTPException(status_code=404, detail=f"Order #{order_id} not found")

    return templates.TemplateResponse(
        request=request,
        name="order_detail.html",
        context={
            "active_page": "dashboard",
            "order": order,
            "msg": msg,
            "err": err,
        },
    )


@router.get("/logs", response_class=HTMLResponse)
async def logs_page(
    request: Request,
    action: str | None = None,
    db: AsyncSession = Depends(get_db),
) -> HTMLResponse:
    logs = await order_service.list_order_logs(db, action=action or None, limit=150)
    return templates.TemplateResponse(
        request=request,
        name="logs.html",
        context={
            "active_page": "logs",
            "logs": logs,
            "filter_action": action or "",
        },
    )


@router.get("/architecture", response_class=HTMLResponse)
async def architecture_page(request: Request) -> HTMLResponse:
    settings = get_settings()
    db_ok, db_detail = await check_db_health()
    ml_service = get_ml_service()
    metrics = ml_service.get_metrics()

    return templates.TemplateResponse(
        request=request,
        name="architecture.html",
        context={
            "active_page": "architecture",
            "metrics": metrics,
            "db_ok": db_ok,
            "db_detail": db_detail,
            "db_mode": "PostgreSQL / Supabase Supavisor" if settings.is_postgres else "Local SQLite (Fallback)",
            "ml_loaded": ml_service.is_loaded,
            "openai_configured": bool(
                settings.OPENAI_API_KEY and not settings.OPENAI_API_KEY.startswith("sk-proj-your-")
            ),
            "openai_model": settings.OPENAI_MODEL,
        },
    )
