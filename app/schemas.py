"""Pydantic v2 request and response schemas."""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class PriorityEnum(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class OrderStatusEnum(str, Enum):
    PENDING = "Pending"
    PROCESSING = "Processing"
    COMPLETED = "Completed"
    CANCELLED = "Cancelled"


class OrderCreate(BaseModel):
    customer_name: str = Field(..., min_length=2, max_length=150, examples=["Nguyen Van A"])
    product_description: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        examples=["Khẩn cấp giao hỏa tốc trong ngày bộ lưu điện UPS 3000VA cho bệnh viện"],
    )
    priority: PriorityEnum | None = Field(
        default=None,
        description="Leave null to auto-classify using the ML model (.pkl).",
    )
    status: OrderStatusEnum = Field(default=OrderStatusEnum.PENDING)


class OrderUpdate(BaseModel):
    customer_name: str | None = Field(default=None, min_length=2, max_length=150)
    product_description: str | None = Field(default=None, min_length=3, max_length=2000)
    priority: PriorityEnum | None = None
    status: OrderStatusEnum | None = None
    reclassify: bool = Field(
        default=False,
        description="If true and product_description changes, re-run ML classifier.",
    )


class OrderLogResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    order_id: int
    action: str
    priority_at_log: str
    email_subject: str | None = None
    email_body: str | None = None
    llm_model: str | None = None
    status: str
    error_message: str | None = None
    created_at: datetime


class OrderResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    order_id: int
    customer_name: str
    product_description: str
    priority: str
    status: str
    predicted_priority: str | None = None
    confidence_score: float | None = None
    created_at: datetime
    updated_at: datetime


class OrderDetailResponse(OrderResponse):
    logs: list[OrderLogResponse] = []


class PredictRequest(BaseModel):
    product_description: str = Field(..., min_length=3, max_length=2000)


class PredictResponse(BaseModel):
    product_description: str
    normalized_text: str
    predicted_priority: str
    confidence_score: float
    probabilities: dict[str, float]
    model_name: str


class HealthResponse(BaseModel):
    status: str
    database: str
    database_detail: str
    ml_model_loaded: bool
    openai_configured: bool
    environment: str
