"""
소설처럼 읽는 OpenCV
PART 06. 영상 처리 | 챕터 06-2. 프레임 차분 (움직임 감지)

실행 방법:
    uv run python part06/06_2_frame_diff.py
"""

import cv2
import numpy as np

def generate_frames(n: int = 5) -> list[np.ndarray]:
    """움직이는 객체가 있는 프레임 시퀀스 생성."""
    frames = []
    for i in range(n):
        frame = np.full((300, 400, 3), 200, dtype=np.uint8)
        x = 60 + i * 50
        cv2.circle(frame, (x, 150), 40, (80, 120, 220), -1)
        frames.append(frame)
    return frames

def frame_diff(f1: np.ndarray, f2: np.ndarray, threshold: int = 30) -> np.ndarray:
    """두 프레임의 차분 마스크 반환."""
    g1   = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
    g2   = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(g1, g2)
    blur = cv2.GaussianBlur(diff, (5, 5), 0)
    _, thresh = cv2.threshold(blur, threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    return thresh

def main():
    frames = generate_frames(5)

    results = []
    for i in range(1, len(frames)):
        mask = frame_diff(frames[i - 1], frames[i])

        # 움직임 영역에 바운딩 박스
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        vis = frames[i].copy()
        for cnt in contours:
            if cv2.contourArea(cnt) > 200:
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(vis, "MOTION", (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        results.append(vis)
        print(f"프레임 {i}: 움직임 픽셀={np.sum(mask > 0)}")

    canvas = np.hstack(results)
    cv2.imwrite("part06/output_frame_diff.png", canvas)
    print("저장 완료: part06/output_frame_diff.png")

if __name__ == "__main__":
    main()
