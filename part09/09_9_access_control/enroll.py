"""
소설처럼 읽는 OpenCV
PART 09. 종합 프로젝트 | 09-9. 출입 통제 — 얼굴 등록 모듈

설명:
    카메라에서 얼굴을 검출하여 지정한 샘플 수만큼 수집 후 저장합니다.
"""

import cv2
import numpy as np
from pathlib import Path
from face_detector import FaceDetector

DATA_DIR = Path(__file__).parent / "data"

def enroll_face(name: str, n_samples: int = 10):
    DATA_DIR.mkdir(exist_ok=True)
    person_dir = DATA_DIR / name
    person_dir.mkdir(exist_ok=True)

    detector = FaceDetector()
    cap      = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("카메라를 열 수 없습니다. 시뮬레이션 모드로 실행합니다.")
        _simulate_enroll(name, n_samples, person_dir, detector)
        return

    collected = 0
    print(f"{name} 얼굴 등록 시작. {n_samples}장을 수집합니다.")

    while collected < n_samples:
        ret, frame = cap.read()
        if not ret:
            break

        faces = detector.detect(frame)
        for x, y, w, h in faces:
            face_img = frame[y:y + h, x:x + w]
            face_img = cv2.resize(face_img, (128, 128))
            path = person_dir / f"{collected:04d}.png"
            cv2.imwrite(str(path), face_img)
            collected += 1
            print(f"  수집: {collected}/{n_samples}")
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow("Enroll", frame)
        if cv2.waitKey(100) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"등록 완료: {collected}장 저장 → {person_dir}")

def _simulate_enroll(name: str, n_samples: int, person_dir: Path, detector):
    """카메라 없이 합성 이미지로 등록을 시뮬레이션합니다."""
    for i in range(n_samples):
        face = np.full((128, 128, 3), (210, 180, 150), dtype=np.uint8)
        cv2.circle(face, (64, 64), 40, (200, 170, 140), -1)
        # 개인별 약간의 변형
        offset = (i * 3) % 20 - 10
        cv2.circle(face, (50 + offset, 55), 6, (50, 50, 80), -1)
        cv2.circle(face, (78 + offset, 55), 6, (50, 50, 80), -1)
        path = person_dir / f"{i:04d}.png"
        cv2.imwrite(str(path), face)
    print(f"시뮬레이션 등록 완료: {n_samples}장 → {person_dir}")
