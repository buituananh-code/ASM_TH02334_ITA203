# BÁO CÁO KỸ THUẬT ASSIGNMENT
**Môn học:** ITA203 - Phát triển ứng dụng AI với Python  
**Đề tài:** Xây dựng hệ thống hỗ trợ phân loại và đánh giá đơn hàng tự động (Smart Order AI System)

---

## 1. Tổng quan kiến trúc hệ thống

Hệ thống được thiết kế theo kiến trúc phân lớp (Layered Architecture) trên nền tảng **FastAPI**, tách biệt rõ tầng định tuyến (`routers`), tầng nghiệp vụ & AI (`services`), tầng dữ liệu bất đồng bộ (`database`, `models`) và tầng giao diện Server-Side Rendering (`templates`):

```text
Client (Browser / API Consumer)
   │
   ├──► SSR Web UI (app/routers/web.py + Jinja2 Templates)
   │
   └──► Protected REST API (app/routers/api_orders.py + X-API-Key)
           │
           ├──► Order Service (app/services/order_service.py)
           │       ├──► ML Service (app/services/ml_service.py) ──► order_priority_model.pkl
           │       └──► BackgroundTasks ──► LLM Service (app/services/llm_service.py) ──► OpenAI API
           │
           └──► SQLAlchemy AsyncEngine (app/database.py)
                   └──► Supabase PostgreSQL (Supavisor Transaction Pooler - Port 6543)
```

### Thành phần chính:
1. **API Layer (`app/routers/api_orders.py`)**: Cung cấp REST API chuẩn OpenAPI (`/api/orders`, `/api/predict`, `/api/logs`, `/api/model-info`, `/api/health`) với kiểm tra dữ liệu đầu vào bằng Pydantic v2 (`app/schemas.py`).
2. **Web Server-Side Rendering (`app/routers/web.py`, `app/templates/`)**: Dùng Jinja2 render HTML trực tiếp từ server cho Dashboard quản lý đơn hàng, trang chi tiết đơn hàng & lịch sử `OrderLogs`, và trang theo dõi kiến trúc/benchmark mô hình.
3. **Mô-đun xử lý AI**:
   - **Machine Learning (`app/services/ml_service.py`)**: Nạp pipeline `scikit-learn` từ file `ml/order_priority_model.pkl` để dự đoán mức độ ưu tiên (`High`, `Medium`, `Low`) cùng xác suất tin cậy.
   - **LLM (`app/services/llm_service.py`)**: Dùng `openai.AsyncOpenAI` bên trong FastAPI `BackgroundTasks` để soạn thảo email phản hồi khẩn cấp cho các đơn hàng có `priority == "High"` và lưu kết quả vào bảng `order_logs` (`OrderLogs`).

---

## 2. Thiết kế Cơ sở dữ liệu & Bảo mật

### 2.1. Thiết kế Database (`app/models.py`)
- **Bảng `orders`**:
  - `order_id` (`Integer`, Primary Key, Auto-increment)
  - `customer_name` (`String(150)`, Indexed)
  - `product_description` (`Text`)
  - `priority` (`String(20)`, Indexed: `High` / `Medium` / `Low`)
  - `status` (`String(30)`, Indexed: `Pending` / `Processing` / `Completed` / `Cancelled`)
  - `predicted_priority` (`String(20)`, Nullable — lưu nhãn AI dự đoán ban đầu)
  - `confidence_score` (`Float`, Nullable — lưu độ tin cậy của mô hình ML)
  - `created_at`, `updated_at` (`DateTime(timezone=True)`)
- **Bảng `order_logs`**:
  - `id` (`Integer`, Primary Key)
  - `order_id` (`Integer`, Foreign Key -> `orders.order_id`, `ON DELETE CASCADE`)
  - `action` (`String(60)`, vd: `AI_EMAIL_DRAFT`, `ORDER_CREATED`, `ORDER_UPDATED`)
  - `priority_at_log` (`String(20)`)
  - `email_subject` (`String(255)`, Nullable)
  - `email_body` (`Text`, Nullable)
  - `llm_model` (`String(80)`, Nullable)
  - `status` (`String(30)`: `success` / `failed` / `skipped`)
  - `error_message` (`Text`, Nullable)
  - `created_at` (`DateTime(timezone=True)`)

### 2.2. Bảo mật (`app/security.py`) & Logging (`app/logging_config.py`)
- **Xác thực API Key**: Toàn bộ endpoint nghiệp vụ `/api/*` (ngoại trừ `/api/health`) bắt buộc truyền header `X-API-Key`. Hàm `verify_api_key` dùng `secrets.compare_digest` để chống timing attack, trả về `401` nếu thiếu key và `403` nếu sai key.
- **Quản lý bí mật**: `OPENAI_API_KEY`, `DATABASE_URL`, `API_KEY` được nạp qua biến môi trường (`.env` local hoặc Vercel Environment Variables), không lưu cứng khóa thật trong mã nguồn hay HTML template.
- **Logging**: Kết hợp log hệ thống có cấu trúc ra `stdout` (tương thích Vercel Runtime Logs) và audit log lưu trong bảng `order_logs`.

---

## 3. Tiền xử lý dữ liệu & Đánh giá mô hình ML

### 3.1. Tiền xử lý văn bản & Chuẩn hóa thời hạn định lượng (`app/services/text_utils.py`)
Trước khi đưa vào vector hóa, `product_description` đi qua hàm `normalize_text`:
1. Chuẩn hóa Unicode dạng `NFC`, chữ thường, loại bỏ ký tự đặc biệt thừa và chuẩn hóa các lỗi gõ thiếu dấu phổ biến (`toi` → `tôi`, `khong` → `không`...).
2. **Chuẩn hóa ngữ nghĩa thời hạn định lượng (Semantic Timeframe Normalization):** Quy đổi các cụm `<số> + <đơn vị>` (giờ, ngày, tuần, tháng, năm) về đơn vị ngày và ánh xạ thành token ngữ nghĩa trước khi vector hóa TF-IDF:
   - $\le 1$ ngày (giờ, 24h, 1 ngày, trong ngày, hỏa tốc) → `sem_urgent`
   - $2 \text{–} 7$ ngày (2–7 ngày, 1 tuần) → `sem_standard`
   - $> 7$ ngày (10 ngày, 15 ngày, 30 ngày, 2 tuần, 1 tháng, 1 năm...) → `sem_long`
   Việc này tránh hiện tượng TF-IDF nhầm chữ `"ngày"` trong `"trong 30 ngày"` với `"trong ngày"` của đơn hàng khẩn cấp.
3. Gắn token ngữ cảnh có kiểm tra phủ định (ví dụ phân biệt `"cần gấp"` với `"không cần gấp"`).

Sau đó văn bản được vector hóa bằng `TfidfVectorizer` (`sublinear_tf=True`, `ngram_range=(1, 2)`, `max_features=8000`) trong `sklearn.pipeline.Pipeline`.

### 3.2. Kết quả Benchmark 6 cấu hình (`ml/train_model.py`)
Tập dữ liệu `data/orders_dataset.csv` gồm **1.080 mẫu** (80% train / 20% test phân tầng, đánh giá kèm 5-Fold Stratified Cross-Validation):

| Pipeline (Vectorizer + Classifier) | Test Accuracy | Test F1-Macro | 5-Fold CV F1 | Thời gian (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **TfidfVectorizer + LogisticRegression** *(Selected)* | **1.0000** | **1.0000** | **1.0000** | **378.86** |
| TfidfVectorizer + RandomForestClassifier | 1.0000 | 1.0000 | 1.0000 | 3243.82 |
| TfidfVectorizer + DecisionTreeClassifier | 1.0000 | 1.0000 | 1.0000 | 339.26 |
| CountVectorizer + LogisticRegression | 1.0000 | 1.0000 | 1.0000 | 297.26 |
| CountVectorizer + RandomForestClassifier | 1.0000 | 1.0000 | 1.0000 | 3305.05 |
| CountVectorizer + DecisionTreeClassifier | 1.0000 | 1.0000 | 1.0000 | 280.02 |

**Nhận xét lựa chọn mô hình:**
- `RandomForestClassifier` đạt độ chính xác cao nhưng thời gian huấn luyện (~3.24s) và kích thước `.pkl` lớn hơn nhiều.
- `TfidfVectorizer + LogisticRegression` đạt độ chính xác tối đa trên tập kiểm thử & CV5, thời gian chạy nhanh (378.86ms), cho xác suất lớp mượt (`predict_proba`) với độ tự tin cao (>95% cho các trường hợp rõ ràng) và phù hợp nhất với giới hạn dung lượng serverless trên Vercel.

---

## 4. So sánh phương án triển khai (Sync / Async / BackgroundTasks / Cấu trúc Project)

| Tiêu chí | Đồng bộ (Sync) | Bất đồng bộ (Async) | Async + BackgroundTasks (Đang dùng) |
| :--- | :--- | :--- | :--- |
| **Hiệu năng I/O (DB + OpenAI)** | Block worker thread khi chờ PostgreSQL hoặc OpenAI (1–4s). | Non-blocking I/O với `asyncpg` và `AsyncOpenAI`, chịu tải đồng thời tốt hơn. | API trả response ngay sau khi lưu DB (<100ms), tác vụ OpenAI chạy sau response. |
| **Trải nghiệm người dùng (UX)** | Người dùng phải chờ LLM sinh xong email mới thấy đơn hàng được tạo. | Giảm nghẽn server nhưng người dùng vẫn phải đợi nếu gọi LLM trực tiếp trong handler. | Mượt mà tức thì: UI hiển thị đơn hàng ngay, email AI tự cập nhật trong `OrderLogs`. |
| **Độ ổn định trên Serverless** | Dễ chạm timeout nếu nhiều request đồng thời. | An toàn với `NullPool` và `statement_cache_size=0` cho Supavisor cổng 6543. | Phù hợp ASGI trên Vercel; tách riêng session DB mới trong `BackgroundTasks` và bắt lỗi đầy đủ vào `OrderLogs`. |
| **Cấu trúc Project** | Flat script (`main.py` đơn lẻ) khó mở rộng và viết unit test. | Tách router/database nhưng dễ lẫn logic AI vào endpoint. | Phân lớp rõ (`routers` / `services` / `models` / `schemas`) giúp tái sử dụng giữa REST API và SSR Web UI, dễ kiểm thử bằng `pytest`. |

---

## 5. Triển khai Vercel & Supabase Supavisor (Cổng 6543)

- **Vercel Entrypoint**: `vercel.json` điều hướng toàn bộ traffic `/(.*)` qua `api/index.py` (xuất đối tượng ASGI `app`).
- **Xử lý đặc thù Supavisor (Port 6543 - Transaction Mode)**:
  - Chuẩn hóa tự động prefix `postgres://` / `postgresql://` thành `postgresql+asyncpg://` trong `app/config.py`.
  - Loại bỏ tham số `pgbouncer=true` / `sslmode=require` khỏi query string (do `asyncpg` không nhận làm keyword argument) và truyền `ssl="require"` qua `connect_args`.
  - Tắt prepared statement cache (`statement_cache_size=0`, `prepared_statement_cache_size=0`) và bật `NullPool` trên môi trường serverless/Supavisor để tránh lỗi `DuplicatePreparedStatementError` và rò rỉ socket giữa các lần cold/warm start.

---

## 6. Đạo đức AI & Thực hành lập trình sạch

- **Human-in-the-loop**: Email do OpenAI soạn được lưu ở trạng thái **bản nháp (draft)** trong bảng `OrderLogs` để nhân viên kiểm tra trước khi gửi thật cho khách hàng, tránh rủi ro LLM ảo giác (hallucination) thông tin giao hàng/giá cả.
- **Minh bạch quyết định AI**: Giao diện và DB lưu cả `predicted_priority` và `confidence_score` kèm tùy chọn cho phép nhân viên chỉnh sửa thủ công `priority`.
- **Clean Code**: Tuân thủ type hints Python, tách riêng logic khỏi HTTP layer, xử lý ngoại lệ an toàn và kiểm thử tự động bằng `pytest`.
