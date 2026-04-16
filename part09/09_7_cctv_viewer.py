"""
소설처럼 읽는 OpenCV
PART 09. 종합 프로젝트 | 챕터 09-7. CCTV 다채널 뷰어

실행 방법:
    uv run python part09/09_7_cctv_viewer.py

설명:
    여러 카메라 피드를 그리드로 배치하고
    움직임 감지 알림을 오버레이합니다.
"""

import cv2
import numpy as np
import time

NUM_CAMERAS = 4
GRID_COLS   = 2
CELL_W, CELL_H = 320, 240

def generate_camera_frame(cam_id: int, t: float) -> np.ndarray:
    """카메라 프레임 시뮬레이션."""
    colors = [
        (40, 50, 80), (30, 60, 50), (60, 40, 50), (50, 50, 60),
    ]
    frame = np.full((CELL_H, CELL_W, 3), colors[cam_id % 4], dtype=np.uint8)

    # 움직이는 객체
    if cam_id % 2 == 0:
        x = int(20 + (CELL_W - 60) * (0.5 + 0.5 * np.sin(t + cam_id)))
        cv2.rectangle(frame, (x, 100), (x + 40, 160), (180, 180, 200), -1)

    # 카메라 ID 및 타임스탬프
    ts = time.strftime("%H:%M:%S")
    cv2.putText(frame, f"CAM {cam_id + 1:02d}  {ts}",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    return frame

def build_grid(frames: list[np.ndarray]) -> np.ndarray:
    rows = []
    for r in range(0, len(frames), GRID_COLS):
        row_frames = frames[r:r + GRID_COLS]
        while len(row_frames) < GRID_COLS:
            row_frames.append(np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8))
        rows.append(np.hstack(row_frames))
    return np.vstack(rows)

def main():
    t       = time.time()
    frames  = [generate_camera_frame(i, t) for i in range(NUM_CAMERAS)]
    grid    = build_grid(frames)

    cv2.imwrite("part09/output_cctv_viewer.png", grid)
    print(f"CCTV 그리드 저장: {grid.shape}  →  part09/output_cctv_viewer.png")

if __name__ == "__main__":
    main()
