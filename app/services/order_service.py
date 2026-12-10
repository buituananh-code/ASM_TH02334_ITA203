"""Async CRUD and audit logging service for Orders and OrderLogs."""

from sqlalchemy import desc, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.logging_config import logger
from app.models import Order, OrderLog
from app.schemas import OrderCreate, OrderUpdate
from app.services.ml_service import get_ml_service


async def create_order(db: AsyncSession, payload: OrderCreate) -> Order:
    """Create an order, auto-classifying priority with the ML model if priority is omitted."""
    ml_service = get_ml_service()
    prediction = ml_service.predict(payload.product_description)

    predicted_priority = prediction["predicted_priority"]
    confidence = prediction["confidence_score"]
    final_priority = payload.priority.value if payload.priority is not None else predicted_priority

    order = Order(
        customer_name=payload.customer_name.strip(),
        product_description=payload.product_description.strip(),
        priority=final_priority,
        status=payload.status.value,
        predicted_priority=predicted_priority,
        confidence_score=confidence,
    )
    db.add(order)
    await db.flush()

    audit_log = OrderLog(
        order_id=order.order_id,
        action="ORDER_CREATED",
        priority_at_log=order.priority,
        email_subject=None,
        email_body=(
            f"Order created (status={order.status}, priority={order.priority}, "
            f"ml_predicted={predicted_priority}, confidence={confidence:.2%})."
        ),
        llm_model=None,
        status="success",
    )
    db.add(audit_log)
    await db.commit()
    await db.refresh(order)

    logger.info(
        "Created order_id=%s customer=%r priority=%s (ml=%s %.2f)",
        order.order_id,
        order.customer_name,
        order.priority,
        predicted_priority,
        confidence,
    )
    return order


async def list_orders(
    db: AsyncSession,
    *,
    priority: str | None = None,
    status: str | None = None,
    search: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[Order]:
    """List orders with optional filtering by priority, status, and keyword."""
    stmt = select(Order).order_by(desc(Order.order_id))

    if priority and priority in {"High", "Medium", "Low"}:
        stmt = stmt.where(Order.priority == priority)
    if status and status in {"Pending", "Processing", "Completed", "Cancelled"}:
        stmt = stmt.where(Order.status == status)
    if search and search.strip():
        term = f"%{search.strip()}%"
        stmt = stmt.where(
            or_(
                Order.customer_name.ilike(term),
                Order.product_description.ilike(term),
            )
        )

    stmt = stmt.offset(offset).limit(limit)
    result = await db.execute(stmt)
    return list(result.scalars().all())


async def get_order(db: AsyncSession, order_id: int, with_logs: bool = False) -> Order | None:
    """Fetch a single order by ID, optionally eager-loading its OrderLogs."""
    stmt = select(Order).where(Order.order_id == order_id)
    if with_logs:
        stmt = stmt.options(selectinload(Order.logs))
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def update_order(db: AsyncSession, order: Order, payload: OrderUpdate) -> tuple[Order, bool]:
    """Update order fields and return (updated_order, escalated_to_high)."""
    previous_priority = order.priority

    if payload.customer_name is not None:
        order.customer_name = payload.customer_name.strip()
    if payload.product_description is not None:
        order.product_description = payload.product_description.strip()
        if payload.reclassify:
            prediction = get_ml_service().predict(order.product_description)
            order.predicted_priority = prediction["predicted_priority"]
            order.confidence_score = prediction["confidence_score"]
            if payload.priority is None:
                order.priority = prediction["predicted_priority"]
    if payload.priority is not None:
        order.priority = payload.priority.value
    if payload.status is not None:
        order.status = payload.status.value

    escalated_to_high = previous_priority != "High" and order.priority == "High"

    audit_log = OrderLog(
        order_id=order.order_id,
        action="ORDER_UPDATED",
        priority_at_log=order.priority,
        email_subject=None,
        email_body=(
            f"Order updated (status={order.status}, priority={previous_priority}->{order.priority})."
        ),
        llm_model=None,
        status="success",
    )
    db.add(audit_log)
    await db.commit()
    await db.refresh(order)

    logger.info("Updated order_id=%s status=%s priority=%s", order.order_id, order.status, order.priority)
    return order, escalated_to_high


async def delete_order(db: AsyncSession, order: Order) -> None:
    """Delete an order (cascades to OrderLogs)."""
    order_id = order.order_id
    await db.delete(order)
    await db.commit()
    logger.info("Deleted order_id=%s", order_id)


async def list_order_logs(
    db: AsyncSession,
    *,
    order_id: int | None = None,
    action: str | None = None,
    limit: int = 100,
) -> list[OrderLog]:
    """List OrderLogs ordered newest first."""
    stmt = select(OrderLog).order_by(desc(OrderLog.id))
    if order_id is not None:
        stmt = stmt.where(OrderLog.order_id == order_id)
    if action:
        stmt = stmt.where(OrderLog.action == action)
    stmt = stmt.limit(limit)
    result = await db.execute(stmt)
    return list(result.scalars().all())


async def get_order_stats(db: AsyncSession) -> dict[str, int]:
    """Compute dashboard summary counts asynchronously."""
    total = (await db.execute(select(func.count(Order.order_id)))).scalar_one()
    high = (await db.execute(select(func.count(Order.order_id)).where(Order.priority == "High"))).scalar_one()
    medium = (await db.execute(select(func.count(Order.order_id)).where(Order.priority == "Medium"))).scalar_one()
    low = (await db.execute(select(func.count(Order.order_id)).where(Order.priority == "Low"))).scalar_one()
    ai_emails = (
        await db.execute(
            select(func.count(OrderLog.id)).where(
                OrderLog.action == "AI_EMAIL_DRAFT",
                OrderLog.status == "success",
            )
        )
    ).scalar_one()
    return {
        "total": int(total),
        "high": int(high),
        "medium": int(medium),
        "low": int(low),
        "ai_emails": int(ai_emails),
    }
