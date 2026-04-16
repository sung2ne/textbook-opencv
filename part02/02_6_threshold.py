"""
소설처럼 읽는 OpenCV
PART 02. 색상과 화질 | 챕터 02-6. 이진화 (Thresholding)

실행 방법:
    uv run python part02/02_6_threshold.py
"""

import cv2
import numpy as np

def main():
    # 테스트 이미지: 밝기 그라디언트 위에 원
    img = np.zeros((300, 400), dtype=np.uint8)
    for x in range(400):
        img[:, x] = int(x / 400 * 255)
    cv2.circle(img, (200, 150), 80, 200, -1)

    # ── 이진화 방법들 ──────────────────────────────────────────
    _, thresh_binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    _, thresh_otsu   = cv2.threshold(img, 0, 255,
                                     cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_adaptive  = cv2.adaptiveThreshold(img, 255,
                                             cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             cv2.THRESH_BINARY, 11, 2)

    results = [img, thresh_binary, thresh_otsu, thresh_adaptive]
    labels  = ["원본", "고정 임계값(127)", "Otsu 자동", "적응형"]

    for label, r in zip(labels, results):
        white = np.sum(r > 127)
        print(f"{label}: 전경 픽셀={white}")

    row = np.hstack([cv2.cvtColor(r, cv2.COLOR_GRAY2BGR) for r in results])
    cv2.imwrite("part02/output_threshold.png", row)
    print("저장 완료: part02/output_threshold.png")

if __name__ == "__main__":
    main()
