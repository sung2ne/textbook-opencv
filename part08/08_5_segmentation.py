"""
소설처럼 읽는 OpenCV
PART 08. 딥러닝 연동 | 챕터 08-5. 시맨틱 세그멘테이션

실행 방법:
    uv run python part08/08_5_segmentation.py

의존 파일:
    models/fcn_resnet50.onnx  — FCN 또는 DeepLab 계열 모델

설명:
    DNN 세그멘테이션 모델의 입출력 구조와 마스크 적용 방법을 다룹니다.
    모델 파일이 없으면 색상 맵 시각화 예시만 실행합니다.
"""

import cv2
import numpy as np

NUM_CLASSES = 21   # PASCAL VOC 기준

def make_color_map(n: int = 256) -> np.ndarray:
    """세그멘테이션용 컬러 맵 생성."""
    cmap = np.zeros((n, 3), dtype=np.uint8)
    for i in range(n):
        r = g = b = 0
        c = i
        for j in range(8):
            r |= ((c >> 0) & 1) << (7 - j)
            g |= ((c >> 1) & 1) << (7 - j)
            b |= ((c >> 2) & 1) << (7 - j)
            c >>= 3
        cmap[i] = [b, g, r]
    return cmap

def apply_colormap(mask: np.ndarray, cmap: np.ndarray) -> np.ndarray:
    return cmap[mask % len(cmap)]

def main():
    # 더미 세그멘테이션 마스크 생성 (모델 없이 시각화 예시)
    h, w = 400, 600
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[50:200, 50:200]   = 15   # 사람 클래스
    mask[100:350, 250:500] = 12   # 개 클래스
    mask[200:350, 350:550] = 8    # 보트 클래스

    cmap   = make_color_map()
    colored = apply_colormap(mask, cmap)

    img = np.full((h, w, 3), (180, 200, 200), dtype=np.uint8)
    overlay = cv2.addWeighted(img, 0.5, colored, 0.5, 0)

    canvas = np.hstack([img, colored, overlay])
    cv2.imwrite("part08/output_segmentation.png", canvas)
    print(f"컬러 맵 클래스 수: {NUM_CLASSES}")
    print("저장 완료: part08/output_segmentation.png")

if __name__ == "__main__":
    main()
