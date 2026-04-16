"""
소설처럼 읽는 OpenCV
PART 02. 색상과 화질 | 챕터 02-1. 색 공간 변환

실행 방법:
    uv run python part02/02_1_color_spaces.py
"""

import cv2
import numpy as np

def main():
    # 테스트 이미지 생성
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    for x in range(400):
        hue = int(x / 400 * 180)
        img[:, x] = cv2.cvtColor(
            np.uint8([[[hue, 255, 200]]]), cv2.COLOR_HSV2BGR
        )[0][0]

    # BGR → Gray
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # BGR → HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # BGR → LAB
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    # BGR → YCrCb
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)

    print("색 공간 변환 완료")
    print(f"원본  shape: {img.shape}")
    print(f"Gray  shape: {gray.shape}")
    print(f"HSV   shape: {hsv.shape}")
    print(f"LAB   shape: {lab.shape}")
    print(f"YCrCb shape: {ycrcb.shape}")

    # 결과 저장
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    row1 = np.hstack([img, gray_bgr])
    row2 = np.hstack([hsv, lab])
    canvas = np.vstack([row1, row2])
    cv2.imwrite("part02/output_color_spaces.png", canvas)
    print("저장 완료: part02/output_color_spaces.png")

if __name__ == "__main__":
    main()
