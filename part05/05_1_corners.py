"""
소설처럼 읽는 OpenCV
PART 05. 특징점과 매칭 | 챕터 05-1. 코너 검출

실행 방법:
    uv run python part05/05_1_corners.py
"""

import cv2
import numpy as np

def main():
    img = np.zeros((400, 500, 3), dtype=np.uint8)
    cv2.rectangle(img, (50, 50),   (200, 200), (200, 200, 200), 3)
    cv2.rectangle(img, (250, 100), (450, 350), (200, 200, 200), 3)
    cv2.line(img, (50, 350), (250, 150), (200, 200, 200), 2)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Harris 코너 검출
    harris = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.04)
    harris_dilated = cv2.dilate(harris, None)

    harris_result = img.copy()
    harris_result[harris_dilated > 0.01 * harris_dilated.max()] = (0, 0, 255)

    # Shi-Tomasi 코너 검출 (goodFeaturesToTrack)
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=50,
                                      qualityLevel=0.01, minDistance=10)

    shi_result = img.copy()
    if corners is not None:
        corners = np.int32(corners)
        for c in corners:
            x, y = c.ravel()
            cv2.circle(shi_result, (x, y), 5, (0, 255, 0), -1)
        print(f"Shi-Tomasi 검출 코너 수: {len(corners)}")

    canvas = np.hstack([img, harris_result, shi_result])
    cv2.imwrite("part05/output_corners.png", canvas)
    print("저장 완료: part05/output_corners.png")

if __name__ == "__main__":
    main()
