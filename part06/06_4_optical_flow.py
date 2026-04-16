"""
소설처럼 읽는 OpenCV
PART 06. 영상 처리 | 챕터 06-4. 광학 흐름 (Optical Flow)

실행 방법:
    uv run python part06/06_4_optical_flow.py
"""

import cv2
import numpy as np

def make_frame(t: float) -> np.ndarray:
    frame = np.full((400, 600, 3), 200, dtype=np.uint8)
    # 원형 객체 두 개
    x1 = int(80  + 200 * t)
    x2 = int(500 - 150 * t)
    cv2.circle(frame, (x1, 200), 50, (80, 150, 230), -1)
    cv2.circle(frame, (x2, 200), 40, (230, 100, 80), -1)
    return frame

def main():
    prev_frame = make_frame(0.0)
    next_frame = make_frame(0.3)

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    next_gray = cv2.cvtColor(next_frame, cv2.COLOR_BGR2GRAY)

    # Lucas-Kanade 희소 광학 흐름
    prev_pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=100,
                                       qualityLevel=0.01, minDistance=10)

    if prev_pts is not None:
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, next_gray, prev_pts, None,
            winSize=(15, 15), maxLevel=3,
        )

        good_new = next_pts[status == 1]
        good_old = prev_pts[status == 1]

        flow_vis = next_frame.copy()
        for new, old in zip(good_new, good_old):
            a, b = new.ravel().astype(int)
            c, d = old.ravel().astype(int)
            cv2.arrowedLine(flow_vis, (c, d), (a, b), (0, 255, 0), 2, tipLength=0.3)
            cv2.circle(flow_vis, (a, b), 3, (0, 0, 255), -1)
        print(f"LK 추적 포인트 수: {len(good_new)}")

    # Farneback 밀집 광학 흐름
    flow = cv2.calcOpticalFlowFarneback(prev_gray, next_gray, None,
                                        0.5, 3, 15, 3, 5, 1.2, 0)

    # 흐름 벡터를 HSV로 시각화
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros_like(prev_frame)
    hsv[..., 1] = 255
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    dense_vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    canvas = np.hstack([prev_frame, flow_vis, dense_vis])
    cv2.imwrite("part06/output_optical_flow.png", canvas)
    print("저장 완료: part06/output_optical_flow.png")

if __name__ == "__main__":
    main()
