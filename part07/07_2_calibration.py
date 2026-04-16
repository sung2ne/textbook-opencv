"""
소설처럼 읽는 OpenCV
PART 07. 3D 비전 | 챕터 07-2. 카메라 캘리브레이션

실행 방법:
    uv run python part07/07_2_calibration.py
"""

import cv2
import numpy as np

BOARD_SIZE  = (9, 6)   # 체커보드 내부 코너 수 (가로, 세로)
SQUARE_SIZE = 25.0     # 한 칸 크기 (mm)

def generate_chessboard(h: int = 480, w: int = 640,
                        rows: int = 7, cols: int = 10) -> np.ndarray:
    """가상 체커보드 이미지 생성."""
    sq_h, sq_w = h // rows, w // cols
    board = np.zeros((h, w, 3), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                y1, y2 = r * sq_h, (r + 1) * sq_h
                x1, x2 = c * sq_w, (c + 1) * sq_w
                board[y1:y2, x1:x2] = 255
    return board

def synthesize_views(board: np.ndarray, n: int = 5) -> list[np.ndarray]:
    """약간씩 기울인 뷰 생성."""
    views = []
    h, w = board.shape[:2]
    for i in range(n):
        angle = -15 + i * 7
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 0.85)
        warped = cv2.warpAffine(board, M, (w, h), borderValue=(128, 128, 128))
        views.append(warped)
    return views

def main():
    board  = generate_chessboard()
    views  = synthesize_views(board, n=8)

    obj_pts_template = np.zeros((BOARD_SIZE[0] * BOARD_SIZE[1], 3), np.float32)
    obj_pts_template[:, :2] = np.mgrid[0:BOARD_SIZE[0], 0:BOARD_SIZE[1]].T.reshape(-1, 2) * SQUARE_SIZE

    obj_pts_list = []
    img_pts_list = []
    img_size     = None

    for view in views:
        gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, BOARD_SIZE)
        if ret:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_pts_list.append(obj_pts_template)
            img_pts_list.append(corners2)
            img_size = gray.shape[::-1]

    if len(obj_pts_list) < 3:
        print(f"코너 검출 성공: {len(obj_pts_list)}장 (최소 3장 필요)")
        return

    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_pts_list, img_pts_list, img_size, None, None
    )

    print(f"캘리브레이션 완료 (RMS 오차: {ret:.4f})")
    print(f"내부 행렬 K:\n{K}")
    print(f"왜곡 계수: {dist.ravel()}")

    # 왜곡 보정 적용
    undistorted = cv2.undistort(views[-1], K, dist)
    canvas = np.hstack([views[-1], undistorted])
    cv2.imwrite("part07/output_calibration.png", canvas)
    print("저장 완료: part07/output_calibration.png")

if __name__ == "__main__":
    main()
