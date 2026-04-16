"""
소설처럼 읽는 OpenCV
PART 03. 기하 변환 | 챕터 03-6. LUT (Look-Up Table)

실행 방법:
    uv run python part03/03_6_lut.py
"""

import cv2
import numpy as np

def make_s_curve_lut(strength: float = 1.0) -> np.ndarray:
    """S-커브 LUT: 중간 밝기 대비를 강조합니다."""
    x = np.arange(256, dtype=np.float32) / 255.0
    y = 0.5 + (x - 0.5) * (1 + strength * 4 * x * (1 - x))
    y = np.clip(y, 0, 1)
    return (y * 255).astype(np.uint8)

def make_sepia_lut():
    """세피아 톤 LUT (B, G, R 각각)."""
    lut_b = np.clip(np.arange(256) * 0.272 + np.arange(256) * 0.534 * 0.3, 0, 255).astype(np.uint8)
    lut_g = np.clip(np.arange(256) * 0.686, 0, 255).astype(np.uint8)
    lut_r = np.clip(np.arange(256) * 0.989, 0, 255).astype(np.uint8)  # simplified
    return lut_b, lut_g, lut_r

def main():
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    for x in range(400):
        img[:, x] = (int(x * 0.5), 100, int(255 - x * 0.5))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # S-커브
    lut_s = make_s_curve_lut(0.8)
    s_curve = cv2.LUT(gray, lut_s)

    # 네거티브
    lut_neg = np.array([255 - i for i in range(256)], dtype=np.uint8)
    negative = cv2.LUT(img, lut_neg)

    # 세피아
    lut_b, lut_g, lut_r = make_sepia_lut()
    b, g, r = cv2.split(img)
    sepia = cv2.merge([cv2.LUT(b, lut_b), cv2.LUT(g, lut_g), cv2.LUT(r, lut_r)])

    gray_bgr  = cv2.cvtColor(gray,    cv2.COLOR_GRAY2BGR)
    scurve_bgr = cv2.cvtColor(s_curve, cv2.COLOR_GRAY2BGR)

    canvas = np.hstack([img, negative, sepia, scurve_bgr])
    cv2.imwrite("part03/output_lut.png", canvas)
    print("저장 완료: part03/output_lut.png")

if __name__ == "__main__":
    main()
