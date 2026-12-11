"""Unit tests for text preprocessing, ML model loading (.pkl), and priority prediction."""

from app.config import Settings
from app.services.ml_service import get_ml_service
from app.services.text_utils import normalize_text


def test_normalize_text_preserves_vietnamese():
    raw = "  Khẩn cấp!! Giao hỏa tốc UPS-3000VA (SL: 2)...  "
    norm = normalize_text(raw)
    assert "khẩn cấp giao hỏa tốc ups 3000va sl 2" in norm
    assert "sem_urgent" in norm

    assert "sem_standard" in normalize_text("toi cần nhận trong 7 ngày")
    assert "sem_long" in normalize_text("toi cần nhận trong 30 ngày")
    assert "sem_urgent" not in normalize_text("hỏi báo giá tham khảo không cần gấp")


def test_ml_model_predicts_high_medium_low():
    ml = get_ml_service()
    assert ml.is_loaded

    high = ml.predict("Khẩn cấp giao hỏa tốc trong ngày bộ lưu điện UPS 3000VA sự cố server")
    assert high["predicted_priority"] == "High"
    assert 0.0 <= high["confidence_score"] <= 1.0
    assert set(high["probabilities"].keys()) == {"High", "Medium", "Low"}

    medium = ml.predict("Đơn hàng thông thường mua màn hình máy tính giao tiêu chuẩn trong 3 ngày")
    assert medium["predicted_priority"] == "Medium"

    low = ml.predict("Không gấp đặt trước sổ tay văn phòng giao chậm tiết kiệm cuối tháng")
    assert low["predicted_priority"] == "Low"


def test_ml_quantitative_timeframes():
    ml = get_ml_service()
    assert ml.predict("toi cần nhận hàng trong 1 tuần")["predicted_priority"] == "Medium"
    assert ml.predict("toi cần nhận trong 7 ngày")["predicted_priority"] == "Medium"
    assert ml.predict("toi cần nhận trong vòng 15 ngày")["predicted_priority"] == "Low"
    assert ml.predict("toi cần nhận trong 30 ngày")["predicted_priority"] == "Low"
    assert ml.predict("toi cần tên lửa vào 1 năm tới")["predicted_priority"] == "Low"
    assert ml.predict("tôi cần nhận hàng trong 2 giờ")["predicted_priority"] == "High"


def test_supabase_supavisor_url_normalization():
    settings = Settings(
        DATABASE_URL="postgresql://postgres.abc:secret@aws-0-ap-southeast-1.pooler.supabase.com:6543/postgres?pgbouncer=true&sslmode=require"
    )
    assert settings.effective_database_url == (
        "postgresql+asyncpg://postgres.abc:secret@aws-0-ap-southeast-1.pooler.supabase.com:6543/postgres"
    )
    assert settings.is_postgres is True
    assert settings.is_supabase_pooler is True
