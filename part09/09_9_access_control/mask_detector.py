"""
소설처럼 읽는 OpenCV
PART 09. 종합 프로젝트 | 09-9. 출입 통제 — 마스크 감지 모듈

설명:
    얼굴 하단 영역의 색상 분포로 마스크 착용 여부를 판단합니다.
    실제 배포 시에는 DNN 분류기 교체를 권장합니다.
"""

import cv2
import numpy as np

class MaskDetector:
    """HSV 색상 분석 기반 마스크 착용 감지기."""

    def predict(self, face_img: np.ndarray) -> tuple[bool, float]:
        """
        Args:
            face_img: BGR 얼굴 이미지 (정사각형 권장)

        Returns:
            (has_mask, confidence)  confidence: 0.0 ~ 1.0
        """
        h = face_img.shape[0]
        lower_half = face_img[h // 2:, :]
        hsv = cv2.cvtColor(lower_half, cv2.COLOR_BGR2HSV)

        # 피부색 범위
        skin_mask = cv2.inRange(hsv, np.array([0, 15, 70]),
                                     np.array([25, 170, 255]))
        skin_ratio = np.sum(skin_mask > 0) / (skin_mask.size + 1e-6)

        has_mask   = skin_ratio < 0.35
        confidence = 1.0 - skin_ratio if has_mask else skin_ratio
        return has_mask, float(confidence)
