"""
소설처럼 읽는 OpenCV
PART 06. 영상 처리 | 챕터 06-5. 객체 추적 (Tracker)

실행 방법:
    uv run python part06/06_5_tracker.py

사용 가능한 트래커:
    CSRT    — 정확도 높음, 속도 보통
    KCF     — 속도 빠름, 정확도 보통
    MIL     — 부분 가림에 강함
"""

import cv2
import numpy as np

def generate_sequence(n: int = 30) -> list[np.ndarray]:
    """추적 대상이 움직이는 시퀀스."""
    frames = []
    for i in range(n):
        frame = np.full((400, 600, 3), 200, dtype=np.uint8)
        x = int(50  + 400 * (i / n))
        y = int(200 + 80  * np.sin(2 * np.pi * i / n))
        cv2.rectangle(frame, (x - 40, y - 30), (x + 40, y + 30), (80, 120, 220), -1)
        frames.append(frame)
    return frames

def main():
    frames = generate_sequence(30)

    # CSRT 트래커 생성
    tracker = cv2.TrackerCSRT_create()

    # 첫 프레임에서 ROI 초기화 (자동으로 객체 위치 지정)
    init_bbox = (10, 170, 80, 60)   # (x, y, w, h)
    tracker.init(frames[0], init_bbox)

    results = []
    for i, frame in enumerate(frames):
        success, bbox = tracker.update(frame)
        vis = frame.copy()
        if success:
            x, y, w, h = [int(v) for v in bbox]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(vis, "TRACKING", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(vis, "LOST", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        if i in (0, 10, 20, 29):
            results.append(vis)

    canvas = np.hstack(results)
    cv2.imwrite("part06/output_tracker.png", canvas)
    print("저장 완료: part06/output_tracker.png")

if __name__ == "__main__":
    main()
