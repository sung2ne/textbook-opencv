"""
소설처럼 읽는 OpenCV
PART 09. 종합 프로젝트 | 챕터 09-2. 주차 공간 감지

실행 방법:
    uv run python part09/09_2_parking.py

설명:
    주차 구역 ROI를 미리 정의하고, 배경 제거 + 이진화로
    각 구역의 점유 여부를 판단합니다.
"""

import cv2
import numpy as np

PARKING_SLOTS = [
    {"id": 1, "bbox": (40,  60, 120, 140)},
    {"id": 2, "bbox": (180, 60, 260, 140)},
    {"id": 3, "bbox": (320, 60, 400, 140)},
    {"id": 4, "bbox": (460, 60, 540, 140)},
    {"id": 5, "bbox": (40,  200, 120, 280)},
    {"id": 6, "bbox": (180, 200, 260, 280)},
    {"id": 7, "bbox": (320, 200, 400, 280)},
    {"id": 8, "bbox": (460, 200, 540, 280)},
]

def make_parking_scene(occupied: set[int]) -> np.ndarray:
    """주차장 씬 이미지 생성."""
    img = np.full((350, 600, 3), (80, 80, 80), dtype=np.uint8)
    for slot in PARKING_SLOTS:
        x1, y1, x2, y2 = slot["bbox"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (120, 120, 120), -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (200, 200, 200),  1)
        if slot["id"] in occupied:
            cv2.rectangle(img, (x1 + 5, y1 + 5), (x2 - 5, y2 - 5),
                          (80, 100, 180), -1)
    return img

def check_occupancy(img: np.ndarray, bbox: tuple,
                    threshold: float = 0.15) -> bool:
    """ROI 픽셀 밀도로 차량 존재 여부 판단."""
    x1, y1, x2, y2 = bbox
    roi  = img[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 90, 255, cv2.THRESH_BINARY_INV)
    ratio = np.sum(mask > 0) / mask.size
    return ratio > threshold

def main():
    occupied = {1, 3, 5, 7}
    scene    = make_parking_scene(occupied)

    result   = scene.copy()
    status   = {}

    for slot in PARKING_SLOTS:
        is_occupied = check_occupancy(scene, slot["bbox"])
        status[slot["id"]] = is_occupied
        x1, y1, x2, y2 = slot["bbox"]
        color = (0, 0, 200) if is_occupied else (0, 200, 0)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        label = "OCC" if is_occupied else "FREE"
        cv2.putText(result, label, (x1 + 8, (y1 + y2) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    total    = len(PARKING_SLOTS)
    occupied_n = sum(status.values())
    free_n   = total - occupied_n

    cv2.putText(result, f"TOTAL:{total}  OCC:{occupied_n}  FREE:{free_n}",
                (10, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    canvas = np.hstack([scene, result])
    cv2.imwrite("part09/output_parking.png", canvas)
    print(f"주차 현황: 총 {total}  점유 {occupied_n}  빈자리 {free_n}")
    print("저장 완료: part09/output_parking.png")

if __name__ == "__main__":
    main()
