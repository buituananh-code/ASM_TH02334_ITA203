"""Text preprocessing and semantic timeframe normalization shared between training and inference."""

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCTUATION_RE = re.compile(r"[^\w\s.,~-]", flags=re.UNICODE)
_TRAILING_DOT_COMMA_RE = re.compile(r"(?<!\d)[.,]|[.,](?!\d)")

_UNIT_TO_DAYS: dict[str, float] = {
    "phút": 1.0 / 1440.0,
    "phut": 1.0 / 1440.0,
    "min": 1.0 / 1440.0,
    "mins": 1.0 / 1440.0,
    "minute": 1.0 / 1440.0,
    "minutes": 1.0 / 1440.0,
    "giờ": 1.0 / 24.0,
    "gio": 1.0 / 24.0,
    "tiếng": 1.0 / 24.0,
    "tieng": 1.0 / 24.0,
    "h": 1.0 / 24.0,
    "hr": 1.0 / 24.0,
    "hrs": 1.0 / 24.0,
    "hour": 1.0 / 24.0,
    "hours": 1.0 / 24.0,
    "ngày": 1.0,
    "ngay": 1.0,
    "hôm": 1.0,
    "hom": 1.0,
    "day": 1.0,
    "days": 1.0,
    "tuần": 7.0,
    "tuan": 7.0,
    "week": 7.0,
    "weeks": 7.0,
    "tháng": 30.0,
    "thang": 30.0,
    "month": 30.0,
    "months": 30.0,
    "năm": 365.0,
    "nam": 365.0,
    "year": 365.0,
    "years": 365.0,
}

_UNITS_PATTERN = "|".join(sorted(_UNIT_TO_DAYS.keys(), key=len, reverse=True))

_TIME_RANGE_RE = re.compile(
    rf"(?:\b(?:trong\s+(?:vòng\s+|vong\s+)?|từ\s+|tu\s+|within\s+|in\s+)\b)?"
    rf"(\d+(?:[.,]\d+)?)\s*(?:đến|den|tới|toi|to|-|~)\s*(\d+(?:[.,]\d+)?)\s*({_UNITS_PATTERN})\b",
    flags=re.UNICODE,
)

_TIME_SINGLE_RE = re.compile(
    rf"(?:\b(?:trong\s+(?:vòng\s+|vong\s+)?|vào\s+|vao\s+|sau\s+|khoảng\s+|khoang\s+|within\s+|in\s+|next\s+)\b)?"
    rf"(\d+(?:[.,]\d+)?)\s*({_UNITS_PATTERN})\b(?:\s*(?:tới|toi|nữa|nua|sau|later|ahead))?",
    flags=re.UNICODE,
)

_TYPO_MAP = {
    "toi": "tôi",
    "khong": "không",
    "ko": "không",
    "binh thuong": "bình thường",
    "tieu chuan": "tiêu chuẩn",
    "khan cap": "khẩn cấp",
    "hoa toc": "hỏa tốc",
    "trong ngay": "trong ngày",
    "hom nay": "hôm nay",
    "cuoi thang": "cuối tháng",
    "thang sau": "tháng sau",
    "nam toi": "năm tới",
    "nam sau": "năm sau",
    "tuan nay": "tuần này",
    "tuan sau": "tuần sau",
}

_URGENT_CUE_RE = re.compile(
    r"(?<!không\s)(?<!chưa\s)(?<!not\s)(?<!no\s)(?<!non\s)"
    r"\b(?:trong ngày|hôm nay|hỏa tốc|khẩn cấp|ngay lập tức|giao ngay|giao liền|gấp lắm|cần gấp|sự cố|"
    r"same day|asap|immediately|urgent|emergency|outage)\b",
    flags=re.UNICODE,
)

_STANDARD_CUE_RE = re.compile(
    r"\b(?:tuần này|tuần sau|cuối tuần|giờ hành chính|tiêu chuẩn|bình thường|thông thường|"
    r"standard|normal delivery|regular)\b",
    flags=re.UNICODE,
)

_LONG_CUE_RE = re.compile(
    r"\b(?:tháng sau|cuối tháng|năm tới|năm sau|quý tới|không gấp|không cần gấp|không vội|không cần vội|"
    r"giao chậm|tiết kiệm|lúc nào cũng được|dự trữ kho|"
    r"next month|next year|no rush|non urgent|economy|flexible)\b",
    flags=re.UNICODE,
)


def _days_to_token(days: float) -> str:
    """Map quantitative duration in days to semantic urgency tokens."""
    if days <= 1.0:
        return " sem_urgent sem_immediate "
    if days <= 7.0:
        return " sem_standard sem_week "
    return " sem_long sem_relaxed "


def _replace_time_range(match: re.Match[str]) -> str:
    low_val = float(match.group(1).replace(",", "."))
    high_val = float(match.group(2).replace(",", "."))
    unit = match.group(3)
    days = ((low_val + high_val) / 2.0) * _UNIT_TO_DAYS[unit]
    return _days_to_token(days)


def _replace_time_single(match: re.Match[str]) -> str:
    val = float(match.group(1).replace(",", "."))
    unit = match.group(2)
    days = val * _UNIT_TO_DAYS[unit]
    return _days_to_token(days)


def normalize_text(text: str) -> str:
    """Normalize text and convert numeric/relative timeframes into semantic tokens.

    This prevents bag-of-words/TF-IDF models from confusing phrases like
    'trong 30 ngày' (long/low) with 'trong ngày' (urgent/high).
    """
    if not text:
        return ""

    cleaned = unicodedata.normalize("NFC", str(text)).lower()
    cleaned = _PUNCTUATION_RE.sub(" ", cleaned)
    cleaned = _TRAILING_DOT_COMMA_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    # 1. Normalize common unaccented Vietnamese typos/variants (before cue matching)
    for src, dst in _TYPO_MAP.items():
        cleaned = re.sub(rf"\b{re.escape(src)}\b", dst, cleaned)

    # 2. Convert quantitative duration ranges and single durations into semantic tokens
    cleaned = _TIME_RANGE_RE.sub(_replace_time_range, cleaned)
    cleaned = _TIME_SINGLE_RE.sub(_replace_time_single, cleaned)

    # 3. Reinforce relative non-numeric timeframe cues with negation awareness
    extra_tokens: list[str] = []
    if _URGENT_CUE_RE.search(cleaned):
        extra_tokens.append("sem_urgent")
    if _STANDARD_CUE_RE.search(cleaned):
        extra_tokens.append("sem_standard")
    if _LONG_CUE_RE.search(cleaned):
        extra_tokens.append("sem_long")

    if extra_tokens:
        cleaned = f"{cleaned} {' '.join(extra_tokens)}"

    cleaned = re.sub(r"[.,~-]+", " ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned
