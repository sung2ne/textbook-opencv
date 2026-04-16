"""
소설처럼 읽는 OpenCV
PART 07. 3D 비전 | 챕터 07-1. 카메라 모델

실행 방법:
    uv run python part07/07_1_camera_model.py

설명:
    핀홀 카메라 모델의 내부 파라미터(초점 거리, 주점)와
    왜곡 계수가 이미지에 미치는 영향을 시각화합니다.
"""

import cv2
import numpy as np

def project_points(world_pts: np.ndarray, K: np.ndarray,
                   dist: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """3D 점을 2D 이미지 평면으로 투영합니다."""
    img_pts, _ = cv2.projectPoints(world_pts, rvec, tvec, K, dist)
    return img_pts.reshape(-1, 2)

def main():
    # 카메라 내부 행렬 (인트린직)
    fx, fy = 800, 800   # 초점 거리 (픽셀 단위)
    cx, cy = 320, 240   # 주점 (이미지 중심)
    K = np.array([[fx,  0, cx],
                  [ 0, fy, cy],
                  [ 0,  0,  1]], dtype=np.float64)

    # 왜곡 계수 (방사 왜곡 k1, k2, k3 / 접선 왜곡 p1, p2)
    dist_none    = np.zeros(5)
    dist_barrel  = np.array([-0.3, 0.1, 0, 0, 0])   # 배럴 왜곡
    dist_pincush = np.array([ 0.3, 0.1, 0, 0, 0])   # 핀쿠션 왜곡

    # 격자 패턴 3D 점
    world_pts = np.array([[x, y, 5.0]
                          for y in np.linspace(-2, 2, 9)
                          for x in np.linspace(-2, 2, 9)], dtype=np.float64)

    rvec = np.zeros(3)
    tvec = np.array([0.0, 0.0, 0.0])

    canvas = np.ones((480, 640, 3), dtype=np.uint8) * 240

    for dist, color in [(dist_none, (0, 0, 0)),
                        (dist_barrel, (200, 50, 50)),
                        (dist_pincush, (50, 50, 200))]:
        pts = project_points(world_pts, K, dist, rvec, tvec)
        for pt in pts:
            x, y = int(pt[0]), int(pt[1])
            if 0 <= x < 640 and 0 <= y < 480:
                cv2.circle(canvas, (x, y), 4, color, -1)

    cv2.putText(canvas, "Black=No dist  Red=Barrel  Blue=Pincushion",
                (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 50, 50), 1)

    cv2.imwrite("part07/output_camera_model.png", canvas)
    print("카메라 내부 행렬 K:")
    print(K)
    print("저장 완료: part07/output_camera_model.png")

if __name__ == "__main__":
    main()
