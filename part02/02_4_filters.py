"""
소설처럼 읽는 OpenCV
PART 02. 색상과 화질 | 챕터 02-4. 필터와 블러

실행 방법:
    uv run python part02/02_4_filters.py
"""

import cv2
import numpy as np

def add_noise(img: np.ndarray, amount: float = 0.02) -> np.ndarray:
    """소금-후추 노이즈 추가."""
    noisy = img.copy()
    total = img.size
    n = int(total * amount)
    coords = [np.random.randint(0, i - 1, n) for i in img.shape[:2]]
    noisy[coords[0], coords[1]] = 255
    coords2 = [np.random.randint(0, i - 1, n) for i in img.shape[:2]]
    noisy[coords2[0], coords2[1]] = 0
    return noisy

def main():
    # 기본 이미지 생성 및 노이즈 추가
    base = np.zeros((300, 400, 3), dtype=np.uint8)
    cv2.circle(base, (200, 150), 100, (200, 150, 80), -1)
    cv2.rectangle(base, (50, 50), (150, 250), (80, 180, 220), -1)
    noisy = add_noise(base)

    # ── 블러 필터들 ────────────────────────────────────────────
    blur_avg      = cv2.blur(noisy, (7, 7))                      # 평균 블러
    blur_gaussian = cv2.GaussianBlur(noisy, (7, 7), 0)           # 가우시안 블러
    blur_median   = cv2.medianBlur(noisy, 7)                     # 미디언 블러 (소금-후추에 강함)
    blur_bilateral = cv2.bilateralFilter(noisy, 9, 75, 75)       # 바이래터럴 (경계 보존)

    # ── 샤프닝 커널 ────────────────────────────────────────────
    kernel_sharpen = np.array([[ 0, -1,  0],
                                [-1,  5, -1],
                                [ 0, -1,  0]], dtype=np.float32)
    sharpened = cv2.filter2D(base, -1, kernel_sharpen)

    results = [noisy, blur_avg, blur_gaussian, blur_median, blur_bilateral, sharpened]
    labels  = ["노이즈", "평균 블러", "가우시안", "미디언", "바이래터럴", "샤프닝"]

    for label, result in zip(labels, results):
        print(f"{label}: 표준편차={result.std():.2f}")

    row1 = np.hstack(results[:3])
    row2 = np.hstack(results[3:])
    canvas = np.vstack([row1, row2])
    cv2.imwrite("part02/output_filters.png", canvas)
    print("저장 완료: part02/output_filters.png")

if __name__ == "__main__":
    main()
