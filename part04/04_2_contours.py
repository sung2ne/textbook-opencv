"""
소설처럼 읽는 OpenCV
PART 04. 특징 검출 | 챕터 04-2. 컨투어(윤곽선) 검출

실행 방법:
    uv run python part04/04_2_contours.py
"""

import cv2
import numpy as np

def main():
    # 여러 도형이 있는 테스트 이미지
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    cv2.rectangle(img, (50,  50),  (200, 200), (255, 255, 255), -1)
    cv2.circle   (img, (350, 120), 80,          (255, 255, 255), -1)
    cv2.ellipse  (img, (500, 300), (70, 40),  30, 0, 360, (255, 255, 255), -1)
    pts = np.array([[100, 300], [180, 380], [60, 370]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (255, 255, 255))

    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    # ── 컨투어 검출 ────────────────────────────────────────────
    contours, hierarchy = cv2.findContours(thresh,
                                           cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)

    print(f"검출된 컨투어 수: {len(contours)}")

    # ── 컨투어 그리기 ──────────────────────────────────────────
    result = img.copy()
    for i, cnt in enumerate(contours):
        color = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0)][i % 4]
        cv2.drawContours(result, [cnt], -1, color, 3)

        # 무게 중심 표시
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.circle(result, (cx, cy), 5, (0, 255, 255), -1)
            print(f"  컨투어 {i}: 무게 중심=({cx}, {cy}), 면적={cv2.contourArea(cnt):.0f}")

    # 바운딩 박스
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(result, (x, y), (x + w, y + h), (200, 200, 0), 1)

    canvas = np.hstack([img, result])
    cv2.imwrite("part04/output_contours.png", canvas)
    print("저장 완료: part04/output_contours.png")

if __name__ == "__main__":
    main()
