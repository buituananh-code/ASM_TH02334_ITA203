"""Async OpenAI email drafting service executed via FastAPI BackgroundTasks."""

import json
import re

from openai import AsyncOpenAI
from sqlalchemy import select

from app.config import get_settings
from app.database import AsyncSessionLocal
from app.logging_config import logger
from app.models import Order, OrderLog


def _parse_email_response(raw_content: str, order: Order) -> tuple[str, str]:
    """Parse JSON or fallback plain text response into (subject, body)."""
    text = (raw_content or "").strip()
    try:
        data = json.loads(text)
        subject = str(data.get("subject", "")).strip()
        body = str(data.get("body", "")).strip()
        if subject and body:
            return subject, body
    except json.JSONDecodeError:
        pass

    # Fallback if model returned markdown-fenced JSON or Subject/Body lines
    fenced = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if fenced:
        try:
            data = json.loads(fenced.group(0))
            subject = str(data.get("subject", "")).strip()
            body = str(data.get("body", "")).strip()
            if subject and body:
                return subject, body
        except json.JSONDecodeError:
            pass

    default_subject = f"[ƯU TIÊN CAO] Xác nhận xử lý khẩn cấp đơn hàng #{order.order_id}"
    return default_subject, text or "Đơn hàng ưu tiên cao của quý khách đang được xử lý khẩn cấp."


async def draft_high_priority_email(order_id: int) -> None:
    """Background task: use OpenAI API to compose an email for a High-priority order and save to OrderLogs."""
    settings = get_settings()
    logger.info("BackgroundTasks started: drafting AI email for order_id=%s", order_id)

    async with AsyncSessionLocal() as session:
        result = await session.execute(select(Order).where(Order.order_id == order_id))
        order = result.scalar_one_or_none()
        if not order:
            logger.warning("BackgroundTasks skipped: order_id=%s not found", order_id)
            return

        if order.priority != "High":
            logger.info("BackgroundTasks skipped: order_id=%s priority=%s is not High", order_id, order.priority)
            return

        if not settings.OPENAI_API_KEY or settings.OPENAI_API_KEY.startswith("sk-proj-your-"):
            log_entry = OrderLog(
                order_id=order.order_id,
                action="AI_EMAIL_DRAFT",
                priority_at_log=order.priority,
                email_subject=f"[CẤU HÌNH THIẾU] Chưa thể soạn email cho đơn #{order.order_id}",
                email_body=None,
                llm_model=settings.OPENAI_MODEL,
                status="skipped",
                error_message="OPENAI_API_KEY is not configured in environment variables.",
            )
            session.add(log_entry)
            await session.commit()
            logger.warning("OPENAI_API_KEY missing; logged skipped status for order_id=%s", order_id)
            return

        system_prompt = (
            "Bạn là chuyên viên chăm sóc khách hàng cao cấp của hệ thống quản lý đơn hàng thông minh. "
            "Hãy soạn một email phản hồi chuyên nghiệp, rõ ràng, lịch sự và thể hiện cam kết xử lý KHẨN CẤP "
            "cho đơn hàng có mức độ ưu tiên HIGH. "
            "Trả về duy nhất một JSON object hợp lệ với đúng 2 khóa: \"subject\" và \"body\". "
            "Ngôn ngữ email khớp với ngôn ngữ trong mô tả sản phẩm (mặc định tiếng Việt nếu mô tả có tiếng Việt)."
        )
        user_prompt = (
            f"Thông tin đơn hàng:\n"
            f"- Mã đơn hàng: #{order.order_id}\n"
            f"- Tên khách hàng: {order.customer_name}\n"
            f"- Mô tả đơn hàng: {order.product_description}\n"
            f"- Mức độ ưu tiên: {order.priority}\n"
            f"- Trạng thái hiện tại: {order.status}\n\n"
            "Hãy soạn email xác nhận đã tiếp nhận ưu tiên cao, cam kết điều phối xử lý ngay và cung cấp hướng dẫn liên hệ hỗ trợ."
        )

        client_kwargs = {
            "api_key": settings.OPENAI_API_KEY,
            "timeout": 25.0,
        }
        if settings.OPENAI_BASE_URL.strip():
            client_kwargs["base_url"] = settings.OPENAI_BASE_URL.strip()

        client = AsyncOpenAI(**client_kwargs)
        try:
            response = await client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.4,
                max_tokens=1500,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or ""
            subject, body = _parse_email_response(content, order)

            log_entry = OrderLog(
                order_id=order.order_id,
                action="AI_EMAIL_DRAFT",
                priority_at_log=order.priority,
                email_subject=subject[:255],
                email_body=body,
                llm_model=settings.OPENAI_MODEL,
                status="success",
                error_message=None,
            )
            session.add(log_entry)
            await session.commit()
            logger.info("AI email draft saved to OrderLogs for order_id=%s", order_id)
        except Exception as exc:
            logger.exception("OpenAI email drafting failed for order_id=%s: %s", order_id, exc)
            log_entry = OrderLog(
                order_id=order.order_id,
                action="AI_EMAIL_DRAFT",
                priority_at_log=order.priority,
                email_subject=f"[LỖI OPENAI] Không thể soạn email đơn #{order.order_id}",
                email_body=None,
                llm_model=settings.OPENAI_MODEL,
                status="failed",
                error_message=str(exc)[:1000],
            )
            session.add(log_entry)
            await session.commit()
        finally:
            await client.close()
