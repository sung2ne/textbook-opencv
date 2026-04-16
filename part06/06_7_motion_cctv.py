"""
소설처럼 읽는 OpenCV
PART 06. 영상 처리 | 챕터 06-7. 미니 프로젝트: 움직임 감지 CCTV

실행 방법:
    uv run python part06/06_7_motion_cctv.py

설명:
    배경 제거 + 컨투어 분석으로 움직임을 감지하고
    이벤트 발생 시 스냅샷을 저장합니다.
"""

import cv2
import numpy as np
from datetime import datetime

def generate_sequence(n: int = 60) -> list[np.ndarray]:
    frames = []
    for i in range(n):
        frame = np.full((480, 640, 3), 190, dtype=np.uint8)
        if i > 20:
            x = int(100 + 300 * ((i - 20) / (n - 20)))
            cv2.rectangle(frame, (x, 200), (x + 60, 280), (80, 100, 180), -1)
        frames.append(frame)
    return frames

class MotionCCTV:
    def __init__(self, min_area: int = 500):
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=100, varThreshold=50, detectShadows=False
        )
        self.min_area  = min_area
        self.events    = []

    def process(self, frame: np.ndarray, frame_idx: int) -> tuple[np.ndarray, bool]:
        fg_mask = self.subtractor.apply(frame)
        kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN,  kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        large = [c for c in contours if cv2.contourArea(c) >= self.min_area]

        vis = frame.copy()
        motion_detected = bool(large)

        for cnt in large:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)

        ts = f"Frame {frame_idx:04d}"
        status = "MOTION!" if motion_detected else "Normal"
        color  = (0, 0, 255) if motion_detected else (0, 200, 0)
        cv2.putText(vis, f"{ts}  [{status}]", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if motion_detected:
            self.events.append(frame_idx)

        return vis, motion_detected

def main():
    cctv   = MotionCCTV(min_area=300)
    frames = generate_sequence(60)

    snapshots = []
    for i, frame in enumerate(frames):
        result, motion = cctv.process(frame, i)
        if motion and (not snapshots or i - cctv.events[-2] > 5 if len(cctv.events) > 1 else True):
            snapshots.append(result.copy())

    print(f"움직임 감지 이벤트: {len(cctv.events)}회  (프레임: {cctv.events[:5]}...)")

    if snapshots:
        canvas = np.hstack(snapshots[:3])
        cv2.imwrite("part06/output_motion_cctv.png", canvas)
        print("저장 완료: part06/output_motion_cctv.png")

if __name__ == "__main__":
    main()
