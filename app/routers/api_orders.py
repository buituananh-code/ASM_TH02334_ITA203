"""Protected REST API router for Orders, ML Prediction, OpenAI Email Drafting, and OrderLogs."""

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.database import check_db_health, get_db
from app.schemas import (
    HealthResponse,
    OrderCreate,
    OrderDetailResponse,
    OrderLogResponse,
    OrderResponse,
    OrderUpdate,
    PredictRequest,
    PredictResponse,
)
from app.security import verify_api_key
from app.services import order_service
from app.services.llm_service import draft_high_priority_email
from app.services.ml_service import get_ml_service

router = APIRouter(prefix="/api", tags=["Orders & AI API"])


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """Public health check endpoint verifying DB, ML model, and OpenAI key status."""
    settings = get_settings()
    db_ok, db_detail = await check_db_health()
    ml_ok = get_ml_service().is_loaded
    openai_ok = bool(settings.OPENAI_API_KEY and not settings.OPENAI_API_KEY.startswith("sk-proj-your-"))

    return HealthResponse(
        status="ok" if (db_ok and ml_ok) else "degraded",
        database="connected" if db_ok else "error",
        database_detail=db_detail,
        ml_model_loaded=ml_ok,
        openai_configured=openai_ok,
        environment=settings.APP_ENV,
    )


@router.post("/predict", response_model=PredictResponse, dependencies=[Depends(verify_api_key)])
async def predict_order_priority(payload: PredictRequest) -> PredictResponse:
    """Predict order priority (High/Medium/Low) using the pre-trained .pkl model."""
    result = get_ml_service().predict(payload.product_description)
    return PredictResponse(**result)


@router.get("/model-info", dependencies=[Depends(verify_api_key)])
async def get_model_info() -> dict:
    """Return ML model metadata and training benchmark results."""
    metrics = get_ml_service().get_metrics()
    if not metrics:
        raise HTTPException(status_code=404, detail="Model metrics file not found.")
    return metrics


@router.get("/orders", response_model=list[OrderResponse], dependencies=[Depends(verify_api_key)])
async def list_orders(
    priority: str | None = Query(default=None, description="Filter by High, Medium, or Low"),
    order_status: str | None = Query(default=None, alias="status", description="Filter by order status"),
    search: str | None = Query(default=None, description="Search by customer or description"),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
) -> list[OrderResponse]:
    orders = await order_service.list_orders(
        db, priority=priority, status=order_status, search=search, limit=limit, offset=offset
    )
    return [OrderResponse.model_validate(o) for o in orders]


@router.post(
    "/orders",
    response_model=OrderResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_api_key)],
)
async def create_order(
    payload: OrderCreate,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
) -> OrderResponse:
    """Create a new order; auto-predict priority if omitted and draft email in BackgroundTasks for High priority."""
    order = await order_service.create_order(db, payload)
    if order.priority == "High":
        background_tasks.add_task(draft_high_priority_email, order.order_id)
    return OrderResponse.model_validate(order)


@router.get("/orders/{order_id}", response_model=OrderDetailResponse, dependencies=[Depends(verify_api_key)])
async def get_order(order_id: int, db: AsyncSession = Depends(get_db)) -> OrderDetailResponse:
    order = await order_service.get_order(db, order_id, with_logs=True)
    if not order:
        raise HTTPException(status_code=404, detail=f"Order #{order_id} not found")
    return OrderDetailResponse.model_validate(order)


@router.patch("/orders/{order_id}", response_model=OrderResponse, dependencies=[Depends(verify_api_key)])
async def update_order(
    order_id: int,
    payload: OrderUpdate,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
) -> OrderResponse:
    order = await order_service.get_order(db, order_id)
    if not order:
        raise HTTPException(status_code=404, detail=f"Order #{order_id} not found")

    updated, escalated_to_high = await order_service.update_order(db, order, payload)
    if escalated_to_high:
        background_tasks.add_task(draft_high_priority_email, updated.order_id)
    return OrderResponse.model_validate(updated)


@router.delete("/orders/{order_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(verify_api_key)])
async def delete_order(order_id: int, db: AsyncSession = Depends(get_db)) -> None:
    order = await order_service.get_order(db, order_id)
    if not order:
        raise HTTPException(status_code=404, detail=f"Order #{order_id} not found")
    await order_service.delete_order(db, order)


@router.post(
    "/orders/{order_id}/draft-email",
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_api_key)],
)
async def trigger_email_draft(
    order_id: int,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
) -> dict[str, str | int]:
    """Queue BackgroundTasks job to compose an OpenAI email for a High-priority order."""
    order = await order_service.get_order(db, order_id)
    if not order:
        raise HTTPException(status_code=404, detail=f"Order #{order_id} not found")
    if order.priority != "High":
        raise HTTPException(
            status_code=400,
            detail=f"Order #{order_id} has priority '{order.priority}'. OpenAI email drafting applies only to 'High' priority orders.",
        )

    background_tasks.add_task(draft_high_priority_email, order.order_id)
    return {
        "message": f"Background task queued to draft OpenAI email for order #{order.order_id}.",
        "order_id": order.order_id,
    }


@router.get("/logs", response_model=list[OrderLogResponse], dependencies=[Depends(verify_api_key)])
async def list_logs(
    order_id: int | None = Query(default=None),
    action: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
) -> list[OrderLogResponse]:
    logs = await order_service.list_order_logs(db, order_id=order_id, action=action, limit=limit)
    return [OrderLogResponse.model_validate(log) for log in logs]
