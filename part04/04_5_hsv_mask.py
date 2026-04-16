"""
소설처럼 읽는 OpenCV
PART 04. 특징 검출 | 챕터 04-5. HSV 색상 마스킹

실행 방법:
    uv run python part04/04_5_hsv_mask.py
"""

import cv2
import numpy as np

# HSV 범위 사전: (lower, upper)
COLOR_RANGES = {
    "red"    : (np.array([0, 120, 70]),   np.array([10, 255, 255])),
    "green"  : (np.array([36, 100, 50]),  np.array([86, 255, 255])),
    "blue"   : (np.array([94, 80, 50]),   np.array([126, 255, 255])),
    "yellow" : (np.array([22, 100, 100]), np.array([38, 255, 255])),
}

def mask_color(img_hsv: np.ndarray, color: str) -> np.ndarray:
    lower, upper = COLOR_RANGES[color]
    mask = cv2.inRange(img_hsv, lower, upper)
    # 빨간색은 0°와 360° 양쪽에 걸쳐 있어 두 범위를 합산
    if color == "red":
        lower2 = np.array([170, 120, 70])
        upper2 = np.array([180, 255, 255])
        mask2  = cv2.inRange(img_hsv, lower2, upper2)
        mask   = cv2.bitwise_or(mask, mask2)
    return mask

def main():
    # 다양한 색의 도형이 있는 테스트 이미지
    img = np.zeros((300, 500, 3), dtype=np.uint8)
    cv2.rectangle(img, (10,  10),  (120, 120), (0, 0, 220),   -1)  # 빨간색 (BGR)
    cv2.circle   (img, (210, 65),  55,          (0, 220, 0),   -1)  # 초록색
    cv2.rectangle(img, (290, 10),  (480, 120), (220, 0, 0),   -1)  # 파란색
    cv2.ellipse  (img, (150, 230), (100, 50), 0, 0, 360, (0, 220, 220), -1)  # 노란색

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    results = [img]
    for color in ["red", "green", "blue", "yellow"]:
        mask    = mask_color(hsv, color)
        kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask    = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        masked  = cv2.bitwise_and(img, img, mask=mask)
        results.append(masked)
        print(f"{color}: 마스크 픽셀 수={np.sum(mask > 0)}")

    canvas = np.hstack(results)
    cv2.imwrite("part04/output_hsv_mask.png", canvas)
    print("저장 완료: part04/output_hsv_mask.png")

if __name__ == "__main__":
    main()
