"""
소설처럼 읽는 OpenCV
PART 06. 영상 처리 | 챕터 06-3. 배경 제거 (Background Subtraction)

실행 방법:
    uv run python part06/06_3_background_subtraction.py
"""

import cv2
import numpy as np

def generate_sequence(n: int = 30) -> list[np.ndarray]:
    """움직이는 공이 있는 프레임 시퀀스."""
    frames = []
    for i in range(n):
        frame = np.full((300, 400, 3), 200, dtype=np.uint8)
        # 배경 노이즈
        noise = np.random.randint(-10, 10, frame.shape, dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        # 전경 객체
        x = int(20 + (360) * (i / n))
        cv2.circle(frame, (x, 150), 35, (50, 100, 220), -1)
        frames.append(frame)
    return frames

def main():
    frames = generate_sequence(30)

    # MOG2
    mog2 = cv2.createBackgroundSubtractorMOG2(history=50, varThreshold=40)

    # KNN
    knn  = cv2.createBackgroundSubtractorKNN(history=50, dist2Threshold=400.0)

    sample_results = []

    for i, frame in enumerate(frames):
        fg_mog2 = mog2.apply(frame)
        fg_knn  = knn.apply(frame)

        if i in (10, 20, 29):
            combined = np.hstack([
                frame,
                cv2.cvtColor(fg_mog2, cv2.COLOR_GRAY2BGR),
                cv2.cvtColor(fg_knn,  cv2.COLOR_GRAY2BGR),
            ])
            sample_results.append(combined)
            print(f"프레임 {i}: MOG2 전경={np.sum(fg_mog2 > 0)}, KNN 전경={np.sum(fg_knn > 0)}")

    canvas = np.vstack(sample_results)
    cv2.imwrite("part06/output_bg_subtraction.png", canvas)
    print("저장 완료: part06/output_bg_subtraction.png")

if __name__ == "__main__":
    main()
