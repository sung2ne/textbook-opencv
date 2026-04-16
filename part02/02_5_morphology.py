"""
소설처럼 읽는 OpenCV
PART 02. 색상과 화질 | 챕터 02-5. 모폴로지 연산

실행 방법:
    uv run python part02/02_5_morphology.py
"""

import cv2
import numpy as np

def main():
    # 이진 마스크 이미지 생성
    mask = np.zeros((300, 400), dtype=np.uint8)
    cv2.rectangle(mask, (50, 50), (200, 250), 255, -1)
    cv2.circle(mask, (300, 150), 80, 255, -1)
    # 노이즈 추가
    noise_coords = np.random.randint(0, [300, 400], size=(200, 2))
    mask[noise_coords[:, 0], noise_coords[:, 1]] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    eroded   = cv2.erode(mask, kernel, iterations=1)       # 침식
    dilated  = cv2.dilate(mask, kernel, iterations=1)      # 팽창
    opened   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)  # 열기 (침식→팽창)
    closed   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # 닫기 (팽창→침식)
    gradient = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, kernel)  # 경계

    results = [mask, eroded, dilated, opened, closed, gradient]
    labels  = ["원본", "침식", "팽창", "열기", "닫기", "경계"]

    row1 = np.hstack([cv2.cvtColor(r, cv2.COLOR_GRAY2BGR) for r in results[:3]])
    row2 = np.hstack([cv2.cvtColor(r, cv2.COLOR_GRAY2BGR) for r in results[3:]])
    canvas = np.vstack([row1, row2])
    cv2.imwrite("part02/output_morphology.png", canvas)

    for label, r in zip(labels, results):
        print(f"{label}: 흰색 픽셀 수={np.sum(r > 0)}")
    print("저장 완료: part02/output_morphology.png")

if __name__ == "__main__":
    main()
