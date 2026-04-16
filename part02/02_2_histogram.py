"""
소설처럼 읽는 OpenCV
PART 02. 색상과 화질 | 챕터 02-2. 히스토그램

실행 방법:
    uv run python part02/02_2_histogram.py
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def main():
    # 어두운 테스트 이미지 생성
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    img[:150, :] = (30, 50, 80)    # 어두운 위쪽
    img[150:, :] = (150, 180, 200) # 밝은 아래쪽
    cv2.circle(img, (200, 150), 80, (200, 100, 50), -1)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ── 히스토그램 계산 ────────────────────────────────────────
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])

    # ── 히스토그램 평탄화 ──────────────────────────────────────
    equalized = cv2.equalizeHist(gray)

    # ── CLAHE (제한 대비 히스토그램 평탄화) ───────────────────
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(gray)

    # matplotlib으로 히스토그램 시각화
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    axes[0][0].imshow(gray, cmap='gray')
    axes[0][0].set_title("원본 (그레이)")
    axes[0][1].imshow(equalized, cmap='gray')
    axes[0][1].set_title("히스토그램 평탄화")
    axes[0][2].imshow(clahe_img, cmap='gray')
    axes[0][2].set_title("CLAHE")

    axes[1][0].plot(cv2.calcHist([gray],      [0], None, [256], [0, 256]))
    axes[1][0].set_title("원본 히스토그램")
    axes[1][1].plot(cv2.calcHist([equalized], [0], None, [256], [0, 256]))
    axes[1][1].set_title("평탄화 히스토그램")
    axes[1][2].plot(cv2.calcHist([clahe_img], [0], None, [256], [0, 256]))
    axes[1][2].set_title("CLAHE 히스토그램")

    plt.tight_layout()
    plt.savefig("part02/output_histogram.png")
    plt.close()
    print("저장 완료: part02/output_histogram.png")

if __name__ == "__main__":
    main()
