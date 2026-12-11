"""Generate a reproducible, bilingual (Vietnamese & English) order priority dataset."""

import csv
import random
from pathlib import Path

SEED = 42
OUTPUT_PATH = Path(__file__).resolve().parent / "orders_dataset.csv"

HIGH_TEMPLATES = [
    "Urgent express replacement for {item}, customer production line stopped today",
    "Khẩn cấp giao hỏa tốc trong ngày {item} cho bệnh viện đang thiếu thiết bị",
    "VIP client needs same-day delivery of {item} before conference tonight",
    "Đơn hàng gấp giao ngay trong {urgent_time} {item} vì thiết bị cũ bị hỏng nặng",
    "Critical server outage requires immediate dispatch of {item} ASAP",
    "Yêu cầu giao gấp trong hôm nay {item} hàng dễ hư hỏng",
    "Emergency priority order {item} deadline strictly before 5 PM today",
    "Khách VIP yêu cầu xử lý ưu tiên cao nhất giao ngay {item} phục vụ sự kiện sáng mai",
    "Defective {item} warranty replacement needed urgently right away",
    "Cần gấp {item} thay thế sự cố mất kết nối hệ thống tại chi nhánh chính",
    "High priority supply {item} express air freight immediately",
    "Đơn hỏa tốc {item} khách hàng thanh toán trước cần nhận trong {urgent_time}",
    "System down emergency spare {item} dispatch immediately with courier",
    "Lỗi nghiêm trọng cần đổi trả gấp {item} trong ngày hôm nay cho khách",
    "Gấp lắm rồi giao liền {item} cho dự án bàn giao ngày mai",
    "Priority escalation broken {item} replacement urgent shipping required",
    "Sự cố khẩn cấp nhà máy cần ngay {item} để vận hành dây chuyền",
    "Flash VIP order {item} same day delivery guaranteed deadline",
    "Cảnh báo thiếu hàng nghiêm trọng cần bổ sung gấp {item} ngay lập tức",
    "Giao gấp {item} trong {urgent_time} khách đang chờ triển khai",
    "Immediate dispatch needed for {item} urgent order",
    "Hỏa tốc {item} sự cố khẩn cần xử lý liền",
    "Tôi cần nhận {item} trong {urgent_time} vì đang cần rất gấp",
]

MEDIUM_TEMPLATES = [
    "Standard delivery order for {item} within {medium_time}",
    "Đơn hàng thông thường mua {item} giao tiêu chuẩn trong {medium_time}",
    "Regular office restock of {item} scheduled for next Wednesday",
    "Khách hàng đặt mua {item} giao giờ hành chính trong {medium_time}",
    "Normal priority purchase {item} for retail store inventory",
    "Đặt hàng {item} phục vụ nhân viên mới nhận việc trong {medium_time}",
    "Standard shipping {item} gift wrapped for upcoming weekend",
    "Mua bổ sung {item} cho văn phòng giao hàng bình thường trong {medium_time}",
    "Online order {item} standard courier tracking requested",
    "Đơn thương mại điện tử {item} giao hàng tiêu chuẩn thanh toán khi nhận",
    "Scheduled weekly order for {item} normal processing queue",
    "Cần đặt {item} cho phòng kế toán giao trong vòng {medium_time}",
    "Mid-tier business order {item} standard ground shipping",
    "Khách quen đặt lại {item} giao theo lịch hẹn tuần này",
    "Routine hardware upgrade {item} deliver within {medium_time}",
    "Đơn hàng {item} gói vận chuyển tiêu chuẩn toàn quốc trong {medium_time}",
    "Customer bought {item} standard packaging and normal delivery",
    "Đặt mua {item} dùng cho lớp học giao bình thường trong {medium_time}",
    "Replenish store shelf with {item} standard distribution cycle",
    "Yêu cầu giao {item} trong {medium_time} tại địa chỉ công ty",
    "Tôi cần nhận {item} trong {medium_time}",
    "Order {item} normal shipping {medium_time}",
]

LOW_TEMPLATES = [
    "No rush economy shipping for {item} deliver within {long_time}",
    "Không gấp đặt trước {item} giao tiết kiệm trong {long_time} cũng được",
    "Bulk inquiry and sample catalog for {item} flexible timeline",
    "Đặt hàng dự trữ kho {item} giao trong {long_time} không yêu cầu gấp",
    "Pre-order future stock of {item} low priority economy freight {long_time}",
    "Mua thêm phụ kiện dự phòng {item} giao trong vòng {long_time}",
    "Non-urgent restock {item} standard slow post {long_time}",
    "Khách hỏi tham khảo và đặt thử {item} giao chậm trong {long_time}",
    "Optional archive supplies {item} no deadline within {long_time} is fine",
    "Đơn hàng khuyến mãi {item} chấp nhận thời gian chờ {long_time}",
    "Low priority clearance bundle {item} economy ground parcel {long_time}",
    "Chưa cần dùng ngay đặt {item} để {long_time} sau giao cũng được",
    "Routine backorder {item} consolidate with shipment in {long_time}",
    "Gom đơn hàng nhỏ {item} gửi chung chuyến trong {long_time} để giảm phí ship",
    "Sample display items {item} no urgency at all",
    "Đặt vật tư dự phòng {item} cho {long_time} tới không cần gấp",
    "Economy bulk order {item} flexible delivery window {long_time}",
    "Quà tặng sự kiện {item} đặt sớm giao từ từ trong {long_time}",
    "Non-critical {item} lowest shipping cost preferred",
    "Bổ sung {item} giao lúc nào cũng được trong {long_time} không vội",
    "Tôi cần nhận {item} vào {long_time} tới",
    "Tôi cần nhận {item} trong vòng {long_time}",
]

URGENT_TIMES = ["30 phút", "1 giờ", "2 giờ", "4 tiếng", "12 giờ", "24 giờ", "1 ngày", "2 hours", "1 day"]
MEDIUM_TIMES = ["2 ngày", "3 ngày", "4 ngày", "5 ngày", "6 ngày", "7 ngày", "1 tuần", "3 to 5 days", "1 week"]
LONG_TIMES = [
    "10 ngày", "14 ngày", "15 ngày", "20 ngày", "30 ngày", "45 ngày", "60 ngày",
    "2 tuần", "3 tuần", "1 tháng", "2 tháng", "6 tháng", "1 năm",
    "15 days", "30 days", "2 weeks", "1 month", "1 year",
]

SHARED_ITEMS = [
    "máy chủ Dell PowerEdge", "bộ lưu điện UPS 3000VA", "thiết bị mạng Cisco Switch",
    "laptop văn phòng Core i5", "màn hình máy tính 24 inch", "bàn phím cơ không dây",
    "chuột Logitech văn phòng", "máy in laser trắng đen", "ghế công thái học",
    "tai nghe họp trực tuyến", "router WiFi 6", "ổ cứng SSD 1TB",
    "giấy in A4 thùng 5 ram", "camera an ninh IP", "bút bi và sổ tay văn phòng",
    "máy in hóa đơn POS", "cáp quang công nghiệp", "nguồn server dự phòng",
    "enterprise firewall appliance", "27-inch IPS monitor", "wireless keyboard combo",
    "laser printer toner cartridge", "USB-C docking station", "external SSD backup drive",
    "server NVMe RAID controller", "POS terminal unit", "industrial PLC module",
    "office ergonomic chair", "network patch cable", "desk accessories bundle",
]

SHORT_NATURAL_SAMPLES = [
    # High (urgent / <= 1 day)
    ("Giao hỏa tốc laptop cho sếp đi công tác chiều nay", "High"),
    ("Hỏng máy in tại quầy thu ngân cần thay gấp ngay", "High"),
    ("Urgent server crash need SSD replacement today", "High"),
    ("Khách VIP cần nhận màn hình ngay trong 2 tiếng", "High"),
    ("Đơn hàng khẩn cấp giao liền bộ lưu điện UPS", "High"),
    ("Cần gấp thuốc và thiết bị y tế giao hỏa tốc", "High"),
    ("Emergency order broken router at main office", "High"),
    ("Giao ngay trong ngày hôm nay không thể trễ", "High"),
    ("Tôi cần nhận hàng trong 1 ngày", "High"),
    ("Tôi cần nhận trong 2 giờ nữa", "High"),
    ("toi can nhan hang trong ngay hom nay", "High"),
    ("Need delivery within 4 hours urgently", "High"),

    # Medium (standard / 2-7 days or 1 week)
    ("Mua 2 màn hình giao bình thường trong 3 ngày", "Medium"),
    ("Đặt laptop cho nhân viên giao giờ hành chính tuần này", "Medium"),
    ("Standard order wireless mouse and keyboard 3-5 days", "Medium"),
    ("Mua ghế văn phòng giao tiêu chuẩn cuối tuần", "Medium"),
    ("Đơn hàng bình thường bộ phát WiFi giao trong tuần", "Medium"),
    ("Regular purchase printer toner normal delivery", "Medium"),
    ("Khách đặt mua máy in giao hàng tiêu chuẩn", "Medium"),
    ("Tôi cần nhận hàng trong 1 tuần", "Medium"),
    ("toi cần nhận hàng trong 1 tuần", "Medium"),
    ("Tôi cần nhận trong 7 ngày", "Medium"),
    ("toi cần nhận trong 7 ngày", "Medium"),
    ("Tôi cần nhận trong vòng 5 ngày", "Medium"),
    ("Giao hàng trong 3 ngày tới", "Medium"),
    ("Tôi cần đặt hàng giao trong 2 ngày", "Medium"),
    ("Deliver within 1 week standard shipping", "Medium"),

    # Low (long / >= 8 days, months, years, no rush)
    ("Đặt thêm sổ tay tháng sau giao cũng được không gấp", "Low"),
    ("No rush ship whenever ready next month economy", "Low"),
    ("Mua dự phòng dây cáp giao chậm tiết kiệm phí", "Low"),
    ("Khách hỏi tham khảo báo giá sỉ không yêu cầu gấp", "Low"),
    ("Low priority sample order flexible delivery date", "Low"),
    ("Chưa cần gấp gom chung chuyến cuối tháng giao", "Low"),
    ("Economy shipping accessories no deadline", "Low"),
    ("Tôi cần nhận trong vòng 15 ngày", "Low"),
    ("toi cần nhận trong vòng 15 ngày", "Low"),
    ("Tôi cần nhận trong 30 ngày", "Low"),
    ("toi cần nhận trong 30 ngày", "Low"),
    ("Tôi cần nhận hàng trong 1 tháng", "Low"),
    ("Tôi cần hàng vào 1 năm tới", "Low"),
    ("toi cần tên lửa vào 1 năm tới", "Low"),
    ("Giao trong 2 tuần nữa cũng được", "Low"),
    ("Đặt hàng giao sau 20 ngày không cần vội", "Low"),
    ("Cần nhận sản phẩm trong 2 tháng tới", "Low"),
    ("Delivery in 30 days no rush", "Low"),
]


def generate_dataset(rows_per_class: int = 300) -> list[dict[str, str]]:
    rng = random.Random(SEED)
    records: list[dict[str, str]] = []

    class_specs = [
        ("High", HIGH_TEMPLATES, URGENT_TIMES),
        ("Medium", MEDIUM_TEMPLATES, MEDIUM_TIMES),
        ("Low", LOW_TEMPLATES, LONG_TIMES),
    ]

    for label, templates, time_choices in class_specs:
        for idx in range(rows_per_class):
            tpl = templates[idx % len(templates)]
            item = rng.choice(SHARED_ITEMS)
            qty = rng.choice([1, 2, 3, 5, 10, 15, 20, 50])
            suffix = rng.choice([
                "",
                f" (SL: {qty})",
                f" - qty {qty} units",
                " [verified customer]",
                " - ghi chú khách hàng",
            ])
            desc = tpl.format(
                item=item,
                urgent_time=rng.choice(time_choices),
                medium_time=rng.choice(time_choices),
                long_time=rng.choice(time_choices),
            )
            records.append({"product_description": f"{desc}{suffix}", "priority": label})

    for text, label in SHORT_NATURAL_SAMPLES:
        for _ in range(4):
            records.append({"product_description": text, "priority": label})

    rng.shuffle(records)
    return records


def main() -> None:
    records = generate_dataset(rows_per_class=300)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["product_description", "priority"])
        writer.writeheader()
        writer.writerows(records)
    print(f"Generated {len(records)} rows -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
