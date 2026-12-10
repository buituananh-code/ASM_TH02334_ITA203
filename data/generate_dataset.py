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
    "Đơn hàng gấp giao ngay trong 2 giờ {item} vì thiết bị cũ bị hỏng nặng",
    "Critical server outage requires immediate dispatch of {item} ASAP",
    "Yêu cầu giao gấp trong hôm nay {item} hàng dễ hư hỏng",
    "Emergency priority order {item} deadline strictly before 5 PM today",
    "Khách VIP yêu cầu xử lý ưu tiên cao nhất giao ngay {item} phục vụ sự kiện sáng mai",
    "Defective {item} warranty replacement needed urgently right away",
    "Cần gấp {item} thay thế sự cố mất kết nối hệ thống tại chi nhánh chính",
    "High priority supply {item} express air freight immediately",
    "Đơn hỏa tốc {item} khách hàng thanh toán trước cần nhận ngay buổi chiều",
    "System down emergency spare {item} dispatch immediately with courier",
    "Lỗi nghiêm trọng cần đổi trả gấp {item} trong ngày hôm nay cho khách",
    "Gấp lắm rồi giao liền {item} cho dự án bàn giao ngày mai",
    "Priority escalation broken {item} replacement urgent shipping required",
    "Sự cố khẩn cấp nhà máy cần ngay {item} để vận hành dây chuyền",
    "Flash VIP order {item} same day delivery guaranteed deadline",
    "Cảnh báo thiếu hàng nghiêm trọng cần bổ sung gấp {item} ngay lập tức",
    "Giao gấp {item} trước trưa nay khách đang chờ triển khai",
    "Immediate dispatch needed for {item} urgent order",
    "Hỏa tốc {item} sự cố khẩn cần xử lý liền",
]

MEDIUM_TEMPLATES = [
    "Standard delivery order for {item} within 3 to 5 business days",
    "Đơn hàng thông thường mua {item} giao tiêu chuẩn trong tuần này",
    "Regular office restock of {item} scheduled for next Wednesday",
    "Khách hàng đặt mua {item} giao giờ hành chính từ 2 đến 4 ngày",
    "Normal priority purchase {item} for retail store inventory",
    "Đặt hàng {item} phục vụ nhân viên mới nhận việc vào tuần sau",
    "Standard shipping {item} gift wrapped for upcoming weekend",
    "Mua bổ sung {item} cho văn phòng giao hàng bình thường không quá gấp",
    "Online order {item} standard courier tracking requested",
    "Đơn thương mại điện tử {item} giao hàng tiêu chuẩn thanh toán khi nhận",
    "Scheduled weekly order for {item} normal processing queue",
    "Cần đặt {item} cho phòng kế toán giao trong vòng 3 ngày làm việc",
    "Mid-tier business order {item} standard ground shipping",
    "Khách quen đặt lại {item} giao theo lịch hẹn thứ năm tuần này",
    "Routine hardware upgrade {item} deliver within normal SLA",
    "Đơn hàng {item} gói vận chuyển nhanh tiêu chuẩn toàn quốc",
    "Customer bought {item} standard packaging and normal delivery",
    "Đặt mua {item} dùng cho lớp học tháng này giao bình thường",
    "Replenish store shelf with {item} standard distribution cycle",
    "Yêu cầu giao {item} trong 3 đến 5 ngày tại địa chỉ công ty",
    "Mua {item} giao hàng tiêu chuẩn vào cuối tuần",
    "Order {item} normal shipping 3 days",
]

LOW_TEMPLATES = [
    "No rush economy shipping for {item} deliver whenever available next month",
    "Không gấp đặt trước {item} giao tiết kiệm cuối tháng cũng được",
    "Bulk inquiry and sample catalog for {item} flexible timeline",
    "Đặt hàng dự trữ kho {item} không yêu cầu thời gian giao cụ thể",
    "Pre-order future stock of {item} low priority economy freight",
    "Mua thêm phụ kiện dự phòng {item} lúc nào tiện đường thì giao",
    "Non-urgent restock {item} standard slow post",
    "Khách hỏi tham khảo và đặt thử {item} giao chậm tiết kiệm chi phí",
    "Optional archive supplies {item} no deadline next few weeks is fine",
    "Đơn hàng khuyến mãi {item} chấp nhận thời gian chờ từ 10 đến 14 ngày",
    "Low priority clearance bundle {item} economy ground parcel",
    "Chưa cần dùng ngay đặt {item} để tháng sau có hàng giao sau",
    "Routine backorder {item} consolidate with next monthly shipment",
    "Gom đơn hàng nhỏ {item} gửi chung chuyến cuối tháng để giảm phí ship",
    "Sample display items {item} no urgency at all",
    "Đặt vật tư dự phòng {item} cho quý tới không cần gấp",
    "Economy bulk order {item} flexible delivery window anytime",
    "Quà tặng sự kiện cuối năm {item} đặt sớm giao từ từ trong 2 tuần",
    "Non-critical {item} lowest shipping cost preferred",
    "Bổ sung {item} giao lúc nào cũng được không vội",
    "Đặt trước {item} giao chậm tiết kiệm không vội",
    "Flexible timeline order {item} low urgency",
]

# Shared items across classes so model learns urgency/context instead of memorizing nouns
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
    ("Giao hỏa tốc laptop cho sếp đi công tác chiều nay", "High"),
    ("Hỏng máy in tại quầy thu ngân cần thay gấp ngay", "High"),
    ("Urgent server crash need SSD replacement today", "High"),
    ("Khách VIP cần nhận màn hình ngay trong 2 tiếng", "High"),
    ("Đơn hàng khẩn cấp giao liền bộ lưu điện UPS", "High"),
    ("Cần gấp thuốc và thiết bị y tế giao hỏa tốc", "High"),
    ("Emergency order broken router at main office", "High"),
    ("Giao ngay trong ngày hôm nay không thể trễ", "High"),
    ("Mua 2 màn hình giao bình thường trong 3 ngày", "Medium"),
    ("Đặt laptop cho nhân viên giao giờ hành chính tuần này", "Medium"),
    ("Standard order wireless mouse and keyboard 3-5 days", "Medium"),
    ("Mua ghế văn phòng giao tiêu chuẩn cuối tuần", "Medium"),
    ("Đơn hàng bình thường bộ phát WiFi giao trong tuần", "Medium"),
    ("Regular purchase printer toner normal delivery", "Medium"),
    ("Khách đặt mua máy in giao hàng tiêu chuẩn", "Medium"),
    ("Đặt thêm sổ tay tháng sau giao cũng được không gấp", "Low"),
    ("No rush ship whenever ready next month economy", "Low"),
    ("Mua dự phòng dây cáp giao chậm tiết kiệm phí", "Low"),
    ("Khách hỏi tham khảo báo giá sỉ không yêu cầu gấp", "Low"),
    ("Low priority sample order flexible delivery date", "Low"),
    ("Chưa cần gấp gom chung chuyến cuối tháng giao", "Low"),
    ("Economy shipping accessories no deadline", "Low"),
]


def generate_dataset(rows_per_class: int = 240) -> list[dict[str, str]]:
    rng = random.Random(SEED)
    records: list[dict[str, str]] = []

    class_specs = [
        ("High", HIGH_TEMPLATES),
        ("Medium", MEDIUM_TEMPLATES),
        ("Low", LOW_TEMPLATES),
    ]

    for label, templates in class_specs:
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
            desc = f"{tpl.format(item=item)}{suffix}"
            records.append({"product_description": desc, "priority": label})

    for text, label in SHORT_NATURAL_SAMPLES:
        for _ in range(3):
            records.append({"product_description": text, "priority": label})

    rng.shuffle(records)
    return records


def main() -> None:
    records = generate_dataset(rows_per_class=240)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["product_description", "priority"])
        writer.writeheader()
        writer.writerows(records)
    print(f"Generated {len(records)} rows -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
