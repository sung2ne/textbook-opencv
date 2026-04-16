"""
소설처럼 읽는 OpenCV
PART 09. 종합 프로젝트 | 09-9. 출입 통제 — 얼굴 검출 모듈
"""

import cv2
import numpy as np

class FaceDetector:
    """Haar Cascade 기반 얼굴 검출기."""

    def __init__(self, min_size: int = 80):
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.min_size = min_size

    def detect(self, img: np.ndarray) -> list[tuple[int, int, int, int]]:
        """
        이미지에서 얼굴을 검출합니다.

        Returns:
            [(x, y, w, h), ...] 형식의 얼굴 영역 목록
        """
        gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(self.min_size, self.min_size),
        )
        return faces.tolist() if len(faces) > 0 else []

    def crop_face(self, img: np.ndarray, x: int, y: int, w: int, h: int,
                  size: int = 128) -> np.ndarray:
        """얼굴 영역을 잘라 정규화된 크기로 반환합니다."""
        roi = img[y:y + h, x:x + w]
        return cv2.resize(roi, (size, size))
