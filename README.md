# Smart Order AI System (ITA203 Assignment)

Hệ thống hỗ trợ phân loại và đánh giá đơn hàng tự động xây dựng bằng **FastAPI**, **SQLAlchemy Async (PostgreSQL / Supabase Supavisor)**, **Scikit-learn (.pkl)**, **OpenAI API (`BackgroundTasks`)** và triển khai trên **Vercel**.

## 1. Tính năng chính

- **Module 1 – Quản lý đơn hàng (FastAPI & SQLAlchemy Async + SSR):**
  - Giao diện web server-side rendering (Jinja2 + Tailwind CSS) cho phép tạo, tìm kiếm, lọc, cập nhật trạng thái và xóa đơn hàng (`Orders`).
  - Các trường dữ liệu cốt lõi: `order_id`, `customer_name`, `product_description`, `priority` (`High`/`Medium`/`Low`), `status` (`Pending`/`Processing`/`Completed`/`Cancelled`).
- **Module 2 – AI phân loại đơn hàng (`scikit-learn` + `.pkl`):**
  - Tiền xử lý văn bản (`normalize_text`) và vector hóa (`TfidfVectorizer` / `CountVectorizer`).
  - Huấn luyện và so sánh 3 thuật toán bắt buộc: `LogisticRegression`, `RandomForestClassifier`, `DecisionTreeClassifier`.
  - Xuất Pipeline tối ưu ra `ml/order_priority_model.pkl` để tự động dự đoán `priority` khi tạo đơn.
- **Module 3 – Tự động soạn thảo phản hồi (OpenAI API + `BackgroundTasks`):**
  - Khi đơn hàng có `priority == "High"`, hệ thống tự động đưa tác vụ gọi **OpenAI API** vào `BackgroundTasks` để soạn email xác nhận/xử lý khẩn cấp và lưu vào bảng `order_logs` (`OrderLogs`).
- **Module 4 – Triển khai Vercel & Supabase (Supavisor Port 6543):**
  - Cấu hình `vercel.json` trỏ tới `api/index.py`.
  - Chuẩn hóa kết nối `postgresql+asyncpg://` với `statement_cache_size=0`, `prepared_statement_cache_size=0` và `NullPool` để chạy ổn định qua Supavisor (Transaction Pooler cổng `6543`).
- **Bảo mật & Giám sát:**
  - Xác thực toàn bộ REST API (`/api/orders`, `/api/predict`, `/api/logs`, `/api/model-info`) qua header `X-API-Key`.
  - Ghi log hệ thống có cấu trúc (`logging`) và lưu audit log trong `OrderLogs`.

## 2. Cấu trúc thư mục

```text
├── api/index.py                 # Entrypoint ASGI cho Vercel
├── app/
│   ├── main.py                  # Khởi tạo FastAPI & lifespan
│   ├── config.py                # Cấu hình .env & chuẩn hóa DATABASE_URL
│   ├── database.py              # AsyncEngine (Supavisor port 6543 ready)
│   ├── models.py                # ORM Orders & OrderLogs
│   ├── schemas.py               # Pydantic v2 schemas
│   ├── security.py              # Xác thực X-API-Key
│   ├── routers/
│   │   ├── api_orders.py        # REST API endpoints
│   │   └── web.py               # Giao diện Web SSR (Jinja2)
│   ├── services/
│   │   ├── text_utils.py        # Tiền xử lý văn bản
│   │   ├── ml_service.py        # Nạp & suy luận từ .pkl
│   │   ├── llm_service.py       # OpenAI Async + BackgroundTasks
│   │   └── order_service.py     # CRUD Async & OrderLogs
│   └── templates/               # Giao diện HTML Jinja2
├── data/
│   ├── generate_dataset.py      # Sinh dữ liệu mẫu đơn hàng
│   └── orders_dataset.csv       # Tập dữ liệu huấn luyện
├── ml/
│   ├── train_model.py           # Train & benchmark ML models -> .pkl
│   ├── order_priority_model.pkl # File mô hình đã huấn luyện
│   └── model_metrics.json       # Kết quả đánh giá mô hình
├── docs/BAO_CAO_KY_THUAT.md     # Báo cáo kỹ thuật môn học
├── tests/                       # Bộ kiểm thử pytest
├── requirements.txt             # Thư viện runtime cho Vercel
├── requirements-dev.txt         # Thư viện kiểm thử local
└── vercel.json                  # Cấu hình serverless Vercel
```

## 3. Cài đặt & chạy Local

```powershell
# 1. Tạo và kích hoạt môi trường ảo
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài đặt dependencies
pip install -r requirements-dev.txt

# 3. Tạo file .env từ mẫu
Copy-Item .env.example .env

# 4. Sinh dữ liệu và huấn luyện mô hình ML (.pkl)
python data/generate_dataset.py
python ml/train_model.py

# 5. Chạy server FastAPI
uvicorn app.main:app --reload --port 8000
```

Truy cập:
- Web UI: `http://127.0.0.1:8000`
- Swagger API Docs: `http://127.0.0.1:8000/docs`

## 4. Chạy kiểm thử

```powershell
pytest -v
```

## 5. Hướng dẫn triển khai lên Supabase & Vercel

1. **Tạo Database trên Supabase:**
   - Tạo Project mới trên Supabase.
   - Vào **Project Settings → Database → Connection string** → chọn **Transaction pooler (Port 6543)**.
   - Lấy chuỗi kết nối dạng:
     `postgresql://postgres.[PROJECT_REF]:[PASSWORD]@aws-0-[REGION].pooler.supabase.com:6543/postgres`
2. **Triển khai lên Vercel:**
   - Đẩy mã nguồn lên GitHub và import vào Vercel Dashboard (hoặc dùng `vercel --prod`).
   - Cấu hình **Environment Variables** trên Vercel Dashboard:
     - `DATABASE_URL`: Chuỗi kết nối Supavisor cổng `6543` ở trên.
     - `OPENAI_API_KEY`: OpenAI API Key (`sk-...`).
     - `OPENAI_MODEL`: `gpt-4o-mini` (khuyến nghị).
     - `API_KEY`: Chuỗi khóa bí mật dùng cho header `X-API-Key`.
   - Deploy và kiểm tra endpoint `/api/health` trên domain `.vercel.app`.
