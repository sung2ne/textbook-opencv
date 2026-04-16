"""
소설처럼 읽는 OpenCV
PART 01. OpenCV 기초 | 챕터 01-6. 도형 그리기

실행 방법:
    uv run python part01/01_6_drawing.py
"""

import cv2
import numpy as np

def main():
    canvas = np.ones((500, 700, 3), dtype=np.uint8) * 245  # 밝은 회색 배경

    # ── 선 ─────────────────────────────────────────────────────
    cv2.line(canvas, (20, 20), (200, 20),  (0, 0, 200),   2)            # 빨간 실선
    cv2.line(canvas, (20, 50), (200, 50),  (0, 150, 0),   4)            # 초록 굵은 선
    cv2.arrowedLine(canvas, (20, 80), (200, 80), (200, 0, 0), 2, tipLength=0.15)  # 화살표

    # ── 사각형 ─────────────────────────────────────────────────
    cv2.rectangle(canvas, (250, 20), (450, 120), (50, 50, 200), 2)      # 테두리
    cv2.rectangle(canvas, (470, 20), (670, 120), (200, 200, 50),  -1)   # 채우기

    # ── 원 / 타원 ──────────────────────────────────────────────
    cv2.circle(canvas,  (100, 220), 80,  (0,   180, 255), 3)            # 원 테두리
    cv2.circle(canvas,  (300, 220), 60,  (255, 100, 0),   -1)           # 원 채우기
    cv2.ellipse(canvas, (500, 220), (120, 70), 30, 0, 360, (0, 200, 100), 2)  # 타원

    # ── 다각형 ─────────────────────────────────────────────────
    pts = np.array([[100, 360], [50, 460], [150, 460]], dtype=np.int32)  # 삼각형
    cv2.polylines(canvas, [pts], isClosed=True, color=(100, 0, 200), thickness=2)
    cv2.fillPoly(canvas, [pts + np.array([200, 0])], (200, 100, 50))    # 채워진 삼각형

    # ── 텍스트 ─────────────────────────────────────────────────
    cv2.putText(canvas, "OpenCV Drawing",
                (50, 490), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2)

    cv2.imwrite("part01/output_drawing.png", canvas)
    print("도형 그리기 결과 저장: part01/output_drawing.png")

if __name__ == "__main__":
    main()
