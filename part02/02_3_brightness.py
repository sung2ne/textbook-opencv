"""
소설처럼 읽는 OpenCV
PART 02. 색상과 화질 | 챕터 02-3. 밝기와 대비 조정

실행 방법:
    uv run python part02/02_3_brightness.py
"""

import cv2
import numpy as np

def adjust_brightness_contrast(img: np.ndarray,
                                alpha: float = 1.0,
                                beta: int = 0) -> np.ndarray:
    """
    밝기/대비 조정.
    - alpha: 대비 (1.0 = 변화 없음, > 1.0 = 증가)
    - beta : 밝기 오프셋 (-255 ~ 255)
    """
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

def gamma_correction(img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """감마 보정."""
    lut = np.array([((i / 255.0) ** (1.0 / gamma)) * 255
                    for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, lut)

def main():
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    for y in range(300):
        for x in range(400):
            img[y, x] = (int(x * 0.6), int(y * 0.8), 100)

    results = {
        "원본"          : img,
        "밝기 +50"      : adjust_brightness_contrast(img, beta=50),
        "밝기 -50"      : adjust_brightness_contrast(img, beta=-50),
        "대비 1.5"      : adjust_brightness_contrast(img, alpha=1.5),
        "감마 0.5"      : gamma_correction(img, 0.5),
        "감마 2.0"      : gamma_correction(img, 2.0),
    }

    for name, result in results.items():
        print(f"{name}: 평균={result.mean():.1f}")

    row1 = np.hstack(list(results.values())[:3])
    row2 = np.hstack(list(results.values())[3:])
    canvas = np.vstack([row1, row2])
    cv2.imwrite("part02/output_brightness.png", canvas)
    print("저장 완료: part02/output_brightness.png")

if __name__ == "__main__":
    main()
