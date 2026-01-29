from ultralytics import YOLO
import cv2

image_path = "car.jpg"
img0 = cv2.imread(image_path)
if img0 is None:
    raise FileNotFoundError(image_path)

model = YOLO("yolov8n.pt")
result = model(img0, conf=0.4, iou=0.5, verbose=False)[0]

CAR_CLASS_ID = 2
img = img0.copy()

cars = []
for b in result.boxes:
    cls_id = int(b.cls[0])
    conf = float(b.conf[0])
    if cls_id == CAR_CLASS_ID:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        area = (x2 - x1) * (y2 - y1)
        cars.append((conf, area, x1, y1, x2, y2))

# ===== เลือกโหมดนับ =====
COUNT_MODE = "all"   # "all" หรือ "best1"

# --- helper: คำนวณตำแหน่งข้อความไม่ให้ทับกัน และวาดพื้นหลังใต้ข้อความ ---
def _get_text_size(text, font, scale, thickness):
    (w, h), baseline = cv2.getTextSize(text, font, scale, thickness)
    return w, h, baseline


def _find_non_overlapping_y(preferred_y, x, text_w, text_h, used_areas, img_h, padding=6, baseline=0):
    """หา y (baseline) ที่ไม่ทับกับพื้นที่ที่ถูกใช้แล้ว"""
    new_y = preferred_y
    step = text_h + padding
    # พยายามเลื่อนขึ้นก่อน ถ้ายังชนก็เลื่อนลง
    for direction in (-1, 1):
        new_y = preferred_y
        while True:
            top = new_y - text_h - baseline - padding
            bottom = new_y + baseline + padding
            if top < 0 or bottom > img_h:
                break
            overlap = False
            for ux1, uy1, ux2, uy2 in used_areas:
                # ตรวจสอบการทับซ้อนตามแนวตั้งและแนวนอนคร่าวๆ
                if not (bottom < uy1 or top > uy2):
                    if not (x + text_w + padding < ux1 or x > ux2):
                        overlap = True
                        break
            if not overlap:
                return new_y
            new_y += direction * step
    # fallback: ปรับให้อยู่ในขอบเขต
    new_y = max(text_h + baseline + padding, min(img_h - baseline - padding, preferred_y))
    return new_y


def _draw_text_with_bg(img, text, x, preferred_y, used_areas, font=cv2.FONT_HERSHEY_SIMPLEX, scale=0.8, thickness=2, text_color=(0,255,0), bg_color=(0,0,0)):
    img_h, img_w = img.shape[:2]
    w, h, baseline = _get_text_size(text, font, scale, thickness)
    y = _find_non_overlapping_y(preferred_y, x, w, h, used_areas, img_h, padding=6, baseline=baseline)
    top_left = (x, y - h - baseline - 4)
    bottom_right = (x + w + 8, y + baseline + 4)
    tx1 = max(0, top_left[0])
    ty1 = max(0, top_left[1])
    tx2 = min(img_w, bottom_right[0])
    ty2 = min(img_h, bottom_right[1])
    cv2.rectangle(img, (tx1, ty1), (tx2, ty2), bg_color, -1)
    cv2.putText(img, text, (x, y), font, scale, text_color, thickness)
    used_areas.append((tx1, ty1, tx2, ty2))


# วาดกล่องและป้ายโดยไม่ให้ข้อความชนกัน
used_areas = []
if COUNT_MODE == "best1":
    if cars:
        conf, area, x1, y1, x2, y2 = max(cars, key=lambda t: t[0])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        ty_pref = y1 - 10 if y1 - 10 > 20 else y1 + 25
        _draw_text_with_bg(img, f"car:{conf:.2f}", x1, ty_pref, used_areas)
    car_count = 1 if cars else 0

else:
    car_count = 0
    # เรียงตามตำแหน่ง y เพื่อช่วยกระจายป้ายให้สวยงาม
    for conf, area, x1, y1, x2, y2 in sorted(cars, key=lambda t: t[3]):
        car_count += 1
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        ty_pref = y1 - 10 if y1 - 10 > 20 else y1 + 25
        _draw_text_with_bg(img, f"car:{conf:.2f}", x1, ty_pref, used_areas)

# แสดงจำนวนรถมุมซ้ายบน พร้อมพื้นหลังเพื่อให้อ่านง่าย
cv2.rectangle(img, (5, 5), (160, 42), (0, 0, 0), -1)
cv2.putText(img, f"Cars: {car_count}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

cv2.imshow("Car Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
