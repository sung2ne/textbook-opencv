"""
소설처럼 읽는 OpenCV
PART 06. 영상 처리 | 챕터 06-1. 비디오 입출력

실행 방법:
    uv run python part06/06_1_video_io.py

설명:
    테스트 영상을 생성하고 VideoWriter로 저장한 뒤
    VideoCapture로 읽어 기본 정보를 출력합니다.
"""

import cv2
import numpy as np

def create_test_video(path: str, n_frames: int = 60, fps: int = 30):
    """움직이는 공이 있는 테스트 영상 생성."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(path, fourcc, fps, (640, 480))

    for i in range(n_frames):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (30, 30, 60)

        # 공 위치
        x = int(50 + (640 - 100) * (i / n_frames))
        y = int(240 + 100 * np.sin(2 * np.pi * i / n_frames))
        cv2.circle(frame, (x, y), 30, (80, 200, 255), -1)

        cv2.putText(frame, f"Frame {i:03d}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        out.write(frame)

    out.release()
    print(f"테스트 영상 생성: {path}  ({n_frames}프레임, {fps}fps)")

def read_video_info(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"열기 실패: {path}")
        return

    fps     = cap.get(cv2.CAP_PROP_FPS)
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total / fps if fps > 0 else 0

    print(f"해상도: {width}x{height}")
    print(f"FPS: {fps:.1f}")
    print(f"총 프레임: {total}")
    print(f"재생 시간: {duration:.2f}초")

    # 중간 프레임 저장
    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
    ret, frame = cap.read()
    if ret:
        cv2.imwrite("part06/output_video_frame.png", frame)
        print("중간 프레임 저장: part06/output_video_frame.png")

    cap.release()

def main():
    video_path = "part06/test_video.mp4"
    create_test_video(video_path)
    read_video_info(video_path)

if __name__ == "__main__":
    main()
