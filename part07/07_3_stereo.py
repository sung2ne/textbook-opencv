"""
소설처럼 읽는 OpenCV
PART 07. 3D 비전 | 챕터 07-3. 스테레오 비전과 깊이 추정

실행 방법:
    uv run python part07/07_3_stereo.py
"""

import cv2
import numpy as np

def generate_stereo_pair(shift: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """좌/우 카메라 이미지 쌍 시뮬레이션."""
    scene = np.full((400, 600, 3), 200, dtype=np.uint8)
    cv2.rectangle(scene, (100, 100), (250, 300), (80, 130, 220), -1)   # 가까운 객체
    cv2.circle   (scene, (450, 200), 80,          (200, 120, 80),  -1)  # 먼 객체

    left  = scene.copy()
    right = np.roll(scene, -shift, axis=1)  # 수평 시차
    return left, right

def main():
    left, right = generate_stereo_pair(shift=25)

    left_gray  = cv2.cvtColor(left,  cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

    # StereoBM으로 시차 맵 계산
    stereo = cv2.StereoBM_create(numDisparities=64, blockSize=15)
    disparity = stereo.compute(left_gray, right_gray)

    # 시각화를 위해 정규화
    disp_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)

    canvas = np.hstack([left, right, disp_color])
    cv2.imwrite("part07/output_stereo.png", canvas)
    print("저장 완료: part07/output_stereo.png")
    print(f"시차 범위: {disparity.min()} ~ {disparity.max()}")

if __name__ == "__main__":
    main()
