"""
소설처럼 읽는 OpenCV
PART 04. 특징 검출 | 챕터 04-3. 컨투어 분석

실행 방법:
    uv run python part04/04_3_contour_analysis.py
"""

import cv2
import numpy as np

def classify_shape(approx: np.ndarray) -> str:
    """꼭짓점 수로 도형을 분류합니다."""
    n = len(approx)
    if n == 3:
        return "삼각형"
    elif n == 4:
        x, y, w, h = cv2.boundingRect(approx)
        ar = w / float(h)
        return "정사각형" if 0.95 <= ar <= 1.05 else "직사각형"
    elif n == 5:
        return "오각형"
    elif n >= 8:
        return "원"
    return f"다각형({n})"

def main():
    img = np.zeros((400, 600, 3), dtype=np.uint8)

    # 다양한 도형
    cv2.rectangle(img, (30, 30), (130, 130), (255, 255, 255), -1)   # 정사각형
    cv2.rectangle(img, (160, 50), (360, 130), (255, 255, 255), -1)  # 직사각형
    cv2.circle   (img, (460, 90), 70, (255, 255, 255), -1)          # 원
    tri = np.array([[50, 370], [150, 250], [250, 370]], dtype=np.int32)
    cv2.fillPoly(img, [tri], (255, 255, 255))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    for cnt in contours:
        area      = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        peri      = cv2.arcLength(cnt, True)
        approx    = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        shape     = classify_shape(approx)

        # 볼록 외형 (convex hull)
        hull = cv2.convexHull(cnt)

        # 최소 외접 사각형
        rect  = cv2.minAreaRect(cnt)
        box   = cv2.boxPoints(rect).astype(np.int32)

        # 그리기
        cv2.drawContours(result, [cnt],   -1, (0, 255, 0),  2)
        cv2.drawContours(result, [hull],  -1, (0, 0, 255),  1)
        cv2.drawContours(result, [box],   -1, (255, 0, 0),  1)

        M = cv2.moments(cnt)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.putText(result, shape, (cx - 30, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            print(f"{shape}: 면적={area:.0f}, 둘레={perimeter:.0f}")

    canvas = np.hstack([img, result])
    cv2.imwrite("part04/output_contour_analysis.png", canvas)
    print("저장 완료: part04/output_contour_analysis.png")

if __name__ == "__main__":
    main()
