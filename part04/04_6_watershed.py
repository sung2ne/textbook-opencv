"""
소설처럼 읽는 OpenCV
PART 04. 특징 검출 | 챕터 04-6. Watershed 알고리즘

실행 방법:
    uv run python part04/04_6_watershed.py
"""

import cv2
import numpy as np

def main():
    # 겹치는 원들이 있는 이미지 (분리 어려운 케이스)
    img = np.zeros((400, 500, 3), dtype=np.uint8)
    cv2.circle(img, (150, 180), 100, (200, 100, 50),  -1)
    cv2.circle(img, (300, 180), 100, (80, 180, 220),  -1)
    cv2.circle(img, (220, 280),  80, (160, 220, 80),  -1)

    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

    # 노이즈 제거
    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    # 확실한 배경: dilate
    sure_bg = cv2.dilate(cleaned, kernel, iterations=3)

    # 거리 변환으로 확실한 전경 찾기
    dist    = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.4 * dist.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)

    # 미결정 영역
    unknown = cv2.subtract(sure_bg, sure_fg)

    # 마커 생성
    _, markers = cv2.connectedComponents(sure_fg)
    markers += 1
    markers[unknown == 255] = 0

    # Watershed 적용
    markers = cv2.watershed(img, markers)

    result = img.copy()
    result[markers == -1] = [0, 0, 255]   # 경계를 빨간색으로

    # 각 영역 색칠
    unique_labels = np.unique(markers)
    colors = [(255, 100, 0), (0, 200, 100), (100, 0, 255), (200, 200, 0)]
    for i, label in enumerate(unique_labels):
        if label > 1:
            result[markers == label] = colors[(i - 2) % len(colors)]

    canvas = np.hstack([img, result])
    cv2.imwrite("part04/output_watershed.png", canvas)
    print("저장 완료: part04/output_watershed.png")
    print(f"분리된 영역 수: {len(unique_labels) - 2}")  # 배경(1), 경계(-1) 제외

if __name__ == "__main__":
    main()
