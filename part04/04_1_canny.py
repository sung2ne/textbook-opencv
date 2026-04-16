"""
소설처럼 읽는 OpenCV
PART 04. 특징 검출 | 챕터 04-1. Canny 엣지 검출

실행 방법:
    uv run python part04/04_1_canny.py
"""

import cv2
import numpy as np

def main():
    # 테스트 이미지 생성
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    cv2.rectangle(img, (50,  50), (200, 200), (200, 150, 80),  -1)
    cv2.circle   (img, (300, 150), 80,         (80, 180, 220),  -1)
    cv2.ellipse  (img, (130, 240), (80, 40), 0, 0, 360, (160, 80, 200), -1)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ── 전처리: 가우시안 블러로 노이즈 억제 ───────────────────
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # ── Canny 엣지 검출 ────────────────────────────────────────
    # threshold1 < threshold2 권장 비율: 1:2 또는 1:3
    edges_tight = cv2.Canny(blurred, 50,  150)   # 좁은 범위 → 선명한 경계만
    edges_wide  = cv2.Canny(blurred, 20,  80)    # 넓은 범위 → 세부 경계까지
    edges_otsu  = cv2.Canny(blurred, *cv2.threshold(blurred, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)[::-1][1:])

    # 엣지를 컬러로 오버레이
    overlay = img.copy()
    overlay[edges_tight > 0] = (0, 0, 255)   # 빨간색으로 경계 표시

    # ── 결과 나란히 배치 ───────────────────────────────────────
    gray_bgr        = cv2.cvtColor(gray,        cv2.COLOR_GRAY2BGR)
    edges_tight_bgr = cv2.cvtColor(edges_tight, cv2.COLOR_GRAY2BGR)
    edges_wide_bgr  = cv2.cvtColor(edges_wide,  cv2.COLOR_GRAY2BGR)

    row1 = np.hstack([img,              gray_bgr])
    row2 = np.hstack([edges_tight_bgr,  edges_wide_bgr])
    canvas = np.vstack([row1, row2])

    cv2.imwrite("part04/output_canny.png", canvas)
    print("Canny 엣지 검출 결과 저장: part04/output_canny.png")
    print(f"tight 엣지 픽셀 수: {np.sum(edges_tight > 0)}")
    print(f"wide  엣지 픽셀 수: {np.sum(edges_wide  > 0)}")

if __name__ == "__main__":
    main()
