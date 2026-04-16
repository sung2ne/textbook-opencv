"""
소설처럼 읽는 OpenCV
PART 06. 영상 처리 | 챕터 06-6. 스레드 캡처 (고성능 영상 처리)

실행 방법:
    uv run python part06/06_6_threaded_capture.py

설명:
    VideoCapture를 별도 스레드에서 실행하면 메인 스레드가 처리에 집중할 수 있어
    프레임 드롭이 줄어듭니다.
"""

import threading
import time
import cv2
import numpy as np

class ThreadedCapture:
    """별도 스레드에서 프레임을 캡처하는 래퍼 클래스."""

    def __init__(self, source):
        self.cap    = cv2.VideoCapture(source)
        self.frame  = None
        self.lock   = threading.Lock()
        self.running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frame

    def read(self) -> np.ndarray | None:
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


def main():
    # 테스트용 더미 소스 (실제 환경에서는 0 또는 영상 경로 사용)
    print("스레드 캡처 데모 (실제 카메라 없이 시뮬레이션)")

    frames_captured = 0
    frames_processed = 0
    start = time.time()

    # 가상 프레임 생성으로 스레드 래퍼 동작 확인
    class DummyCapture(ThreadedCapture):
        def __init__(self):
            self.frame   = None
            self.lock    = threading.Lock()
            self.running = True
            self._thread = threading.Thread(target=self._gen_loop, daemon=True)
            self._thread.start()

        def _gen_loop(self):
            i = 0
            while self.running:
                f = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(f, f"Frame {i}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)
                with self.lock:
                    self.frame = f
                i += 1
                time.sleep(1 / 30)

        def stop(self):
            self.running = False
            self._thread.join(timeout=1.0)

    cap = DummyCapture()
    time.sleep(0.1)

    for _ in range(60):
        frame = cap.read()
        if frame is not None:
            frames_processed += 1
        time.sleep(1 / 60)

    cap.stop()
    elapsed = time.time() - start
    print(f"처리된 프레임: {frames_processed} / {elapsed:.2f}초 = {frames_processed/elapsed:.1f} fps")

if __name__ == "__main__":
    main()
