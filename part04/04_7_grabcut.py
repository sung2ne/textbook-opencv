"""
소설처럼 읽는 OpenCV
PART 04. 특징 검출 | 챕터 04-7. GrabCut 전경 분리

실행 방법:
    uv run python part04/04_7_grabcut.py
"""

import cv2
import numpy as np

def main():
    # 전경 객체가 있는 테스트 이미지
    img = np.zeros((400, 500, 3), dtype=np.uint8)
    img[:] = (100, 160, 80)   # 초록색 배경
    cv2.ellipse(img, (250, 200), (120, 150), 0, 0, 360, (200, 150, 100), -1)  # 살색 타원
    cv2.circle (img, (250, 100), 60, (180, 130, 90), -1)   # 머리
    cv2.circle (img, (225,  85), 8,  (50,  30,  20), -1)   # 왼쪽 눈
    cv2.circle (img, (275,  85), 8,  (50,  30,  20), -1)   # 오른쪽 눈

    # GrabCut 실행
    mask   = np.zeros(img.shape[:2], dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    # 전경이 포함된 ROI 사각형 지정
    rect = (80, 30, 350, 350)   # (x, y, w, h)
    cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

    # 확실한 전경 + 가능한 전경 = 전경 마스크
    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    result  = cv2.bitwise_and(img, img, mask=fg_mask)

    # 배경을 흰색으로
    result[fg_mask == 0] = (255, 255, 255)

    canvas = np.hstack([img, result])
    cv2.imwrite("part04/output_grabcut.png", canvas)
    print("저장 완료: part04/output_grabcut.png")
    print(f"전경 픽셀 수: {np.sum(fg_mask > 0)}")

if __name__ == "__main__":
    main()
