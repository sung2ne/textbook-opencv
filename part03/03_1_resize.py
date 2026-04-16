"""
소설처럼 읽는 OpenCV
PART 03. 기하 변환 | 챕터 03-1. 크기 조정 (Resize)

실행 방법:
    uv run python part03/03_1_resize.py
"""

import cv2
import numpy as np

def main():
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (280, 180), (100, 180, 240), 3)
    cv2.circle(img, (150, 100), 60, (240, 140, 80), -1)

    # 절대 크기 지정
    resized_abs = cv2.resize(img, (450, 300))

    # 비율 지정
    resized_half = cv2.resize(img, None, fx=0.5, fy=0.5)

    # 보간법 비교
    small = cv2.resize(img, (50, 33))
    inter_nearest = cv2.resize(small, (300, 200), interpolation=cv2.INTER_NEAREST)
    inter_linear  = cv2.resize(small, (300, 200), interpolation=cv2.INTER_LINEAR)
    inter_cubic   = cv2.resize(small, (300, 200), interpolation=cv2.INTER_CUBIC)
    inter_lanczos = cv2.resize(small, (300, 200), interpolation=cv2.INTER_LANCZOS4)

    row = np.hstack([inter_nearest, inter_linear, inter_cubic, inter_lanczos])
    cv2.imwrite("part03/output_resize.png", row)
    print("보간법 비교 저장: part03/output_resize.png")
    print(f"원본: {img.shape} → 절대 크기: {resized_abs.shape}")
    print(f"원본: {img.shape} → 절반    : {resized_half.shape}")

if __name__ == "__main__":
    main()
