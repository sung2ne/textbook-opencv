"""
소설처럼 읽는 OpenCV
PART 01. OpenCV 기초 | 챕터 01-3. NumPy와 이미지

실행 방법:
    uv run python part01/01_3_numpy_image.py
"""

import cv2
import numpy as np

def main():
    # NumPy 배열로 이미지 생성
    # OpenCV는 BGR 순서 사용
    h, w = 300, 400

    # 단색 이미지
    blue_img  = np.full((h, w, 3), (255, 0, 0), dtype=np.uint8)   # 파란색
    green_img = np.full((h, w, 3), (0, 255, 0), dtype=np.uint8)   # 초록색
    red_img   = np.full((h, w, 3), (0, 0, 255), dtype=np.uint8)   # 빨간색

    # 그라디언트 이미지
    gradient = np.zeros((h, w, 3), dtype=np.uint8)
    for x in range(w):
        val = int(x / w * 255)
        gradient[:, x] = (val, 0, 255 - val)

    # 이미지 슬라이싱 — ROI(Region of Interest) 추출
    roi = gradient[50:150, 100:300]
    print(f"원본 크기: {gradient.shape}")
    print(f"ROI  크기: {roi.shape}")

    # 픽셀 접근
    pixel_bgr = gradient[150, 200]
    print(f"(150, 200) 픽셀 BGR: {pixel_bgr}")

    # 이미지 합치기
    top    = np.hstack([blue_img, green_img])
    bottom = np.hstack([red_img, gradient])
    canvas = np.vstack([top, bottom])

    cv2.imwrite("part01/output_numpy.png", canvas)
    print("저장 완료: part01/output_numpy.png")

if __name__ == "__main__":
    main()
