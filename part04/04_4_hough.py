"""
소설처럼 읽는 OpenCV
PART 04. 특징 검출 | 챕터 04-4. 허프 변환 (직선/원 검출)

실행 방법:
    uv run python part04/04_4_hough.py
"""

import cv2
import numpy as np

def main():
    # 직선과 원이 있는 테스트 이미지
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    cv2.line(img, (50, 100), (550, 100), (200, 200, 200), 2)
    cv2.line(img, (50, 200), (500, 380), (200, 200, 200), 2)
    cv2.line(img, (100, 50), (100, 380), (200, 200, 200), 2)
    cv2.circle(img, (400, 200), 80, (200, 200, 200), 2)
    cv2.circle(img, (180, 300), 50, (200, 200, 200), 2)

    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    # ── 허프 직선 변환 (확률적) ────────────────────────────────
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180,
                            threshold=50, minLineLength=50, maxLineGap=10)

    line_result = img.copy()
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(line_result, (x1, y1), (x2, y2), (0, 255, 0), 2)
        print(f"검출된 직선 수: {len(lines)}")

    # ── 허프 원 변환 ───────────────────────────────────────────
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT,
                               dp=1, minDist=50,
                               param1=100, param2=30,
                               minRadius=20, maxRadius=120)

    circle_result = img.copy()
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for c in circles[0]:
            cv2.circle(circle_result, (c[0], c[1]), c[2], (0, 0, 255), 2)
            cv2.circle(circle_result, (c[0], c[1]), 2,    (0, 255, 0), 3)
        print(f"검출된 원 수: {len(circles[0])}")

    canvas = np.hstack([img, line_result, circle_result])
    cv2.imwrite("part04/output_hough.png", canvas)
    print("저장 완료: part04/output_hough.png")

if __name__ == "__main__":
    main()
