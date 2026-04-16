"""
소설처럼 읽는 OpenCV
PART 01. OpenCV 기초 | 챕터 01-4. BGR 채널 분리

실행 방법:
    uv run python part01/01_4_channels.py
"""

import cv2
import numpy as np

def main():
    # 테스트 이미지: 색이 뚜렷한 그라디언트
    h, w = 300, 400
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # 파란색 → 빨간색 그라디언트
    for x in range(w):
        ratio = x / w
        b = int(255 * (1 - ratio))
        r = int(255 * ratio)
        img[:, x] = (b, 50, r)

    # ── 채널 분리 ──────────────────────────────────────────────
    # 방법 1: cv2.split()
    b, g, r = cv2.split(img)

    # 방법 2: NumPy 인덱싱 (더 빠름)
    b2 = img[:, :, 0]
    g2 = img[:, :, 1]
    r2 = img[:, :, 2]

    # 각 채널을 BGR 3채널 이미지로 변환해 시각화
    zeros = np.zeros_like(b)
    b_vis = cv2.merge([b, zeros, zeros])
    g_vis = cv2.merge([zeros, g, zeros])
    r_vis = cv2.merge([zeros, zeros, r])

    # ── 채널 합치기 ────────────────────────────────────────────
    merged = cv2.merge([b, g, r])

    # 결과 이미지 나란히 배치
    row1 = np.hstack([img, b_vis])
    row2 = np.hstack([g_vis, r_vis])
    canvas = np.vstack([row1, row2])

    cv2.imwrite("part01/output_channels.png", canvas)
    print("채널 분리 결과 저장: part01/output_channels.png")
    print(f"B 채널 평균: {b.mean():.1f}")
    print(f"G 채널 평균: {g.mean():.1f}")
    print(f"R 채널 평균: {r.mean():.1f}")

    # ── 알파 채널 추가 ────────────────────────────────────────
    alpha = np.full((h, w), 128, dtype=np.uint8)  # 50% 투명도
    bgra = cv2.merge([b, g, r, alpha])
    cv2.imwrite("part01/output_bgra.png", bgra)
    print("BGRA 이미지 저장: part01/output_bgra.png")

if __name__ == "__main__":
    main()
