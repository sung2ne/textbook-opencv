"""
소설처럼 읽는 OpenCV
PART 07. 3D 비전 | 챕터 07-5. PnP 문제와 자세 추정

실행 방법:
    uv run python part07/07_5_solvepnp.py
"""

import cv2
import numpy as np

def draw_axes(img, K, dist, rvec, tvec, length=50):
    """3D 좌표축을 이미지에 그립니다."""
    axes_3d = np.float32([[length, 0, 0], [0, length, 0], [0, 0, -length], [0, 0, 0]])
    axes_2d, _ = cv2.projectPoints(axes_3d, rvec, tvec, K, dist)
    axes_2d = axes_2d.astype(int).reshape(-1, 2)

    origin = tuple(axes_2d[3])
    cv2.arrowedLine(img, origin, tuple(axes_2d[0]), (0, 0, 255), 3, tipLength=0.2)  # X 빨강
    cv2.arrowedLine(img, origin, tuple(axes_2d[1]), (0, 255, 0), 3, tipLength=0.2)  # Y 초록
    cv2.arrowedLine(img, origin, tuple(axes_2d[2]), (255, 0, 0), 3, tipLength=0.2)  # Z 파랑

def main():
    # 가상 카메라 파라미터
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros(5)

    # 정사각형 객체의 3D 코너 (월드 좌표)
    obj_pts = np.float32([
        [0,   0,   0],
        [100, 0,   0],
        [100, 100, 0],
        [0,   100, 0],
    ])

    # 알려진 회전/이동으로 2D 점 생성
    rvec_true = np.array([0.3, 0.2, 0.1])
    tvec_true = np.array([0.0, 0.0, 500.0])

    img_pts, _ = cv2.projectPoints(obj_pts, rvec_true, tvec_true, K, dist)

    # solvePnP로 자세 추정
    success, rvec_est, tvec_est = cv2.solvePnP(
        obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE
    )

    if success:
        print("자세 추정 성공")
        print(f"추정 rvec: {rvec_est.ravel()}")
        print(f"추정 tvec: {tvec_est.ravel()}")

        # 시각화
        canvas = np.ones((480, 640, 3), dtype=np.uint8) * 220
        draw_axes(canvas, K, dist, rvec_est, tvec_est, length=60)

        # 투영된 사각형 그리기
        box_2d = img_pts.astype(int).reshape(-1, 2)
        cv2.polylines(canvas, [box_2d], isClosed=True, color=(80, 80, 80), thickness=2)

        cv2.imwrite("part07/output_solvepnp.png", canvas)
        print("저장 완료: part07/output_solvepnp.png")

if __name__ == "__main__":
    main()
