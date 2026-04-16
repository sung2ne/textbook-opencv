"""
소설처럼 읽는 OpenCV
PART 09. 종합 프로젝트 | 09-9. 출입 통제 — 얼굴 인식 모듈

설명:
    LBPH(Local Binary Pattern Histogram) 알고리즘으로
    등록된 얼굴을 인식합니다.
"""

import cv2
import numpy as np
from pathlib import Path
from face_detector import FaceDetector
from access_logger import AccessLogger

DATA_DIR   = Path(__file__).parent / "data"
MODEL_PATH = Path(__file__).parent / "model.yml"
THRESHOLD  = 80.0   # LBPH 거리 임계값

def train_model() -> cv2.face.LBPHFaceRecognizer | None:
    """등록된 얼굴 데이터로 LBPH 모델을 학습합니다."""
    if not DATA_DIR.exists():
        print("등록된 사용자 없음. enroll 먼저 실행하세요.")
        return None

    persons = [p for p in DATA_DIR.iterdir() if p.is_dir()]
    if not persons:
        return None

    faces, labels, label_map = [], [], {}

    for label_id, person_dir in enumerate(persons):
        label_map[label_id] = person_dir.name
        for img_path in person_dir.glob("*.png"):
            img  = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(img)
                labels.append(label_id)

    if not faces:
        return None

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.save(str(MODEL_PATH))
    print(f"모델 학습 완료: {len(persons)}명, {len(faces)}장")
    return recognizer, label_map

def run_verification():
    """실시간 얼굴 인식 및 출입 확인."""
    result = train_model()
    if result is None:
        return
    recognizer, label_map = result

    detector = FaceDetector()
    logger   = AccessLogger()
    cap      = cv2.VideoCapture(0)

    print("출입 확인 시작. ESC로 종료합니다.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = detector.detect(frame)
        for x, y, w, h in faces:
            gray_face = cv2.cvtColor(
                detector.crop_face(frame, x, y, w, h), cv2.COLOR_BGR2GRAY
            )
            label_id, confidence = recognizer.predict(gray_face)
            name     = label_map.get(label_id, "Unknown")
            is_auth  = confidence < THRESHOLD

            color = (0, 200, 0) if is_auth else (0, 0, 200)
            text  = f"{name} ({confidence:.0f})" if is_auth else "ACCESS DENIED"
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, text, (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if is_auth:
                logger.log(name, "granted")
            else:
                logger.log("Unknown", "denied")

        cv2.imshow("Access Control", frame)
        if cv2.waitKey(30) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

def list_enrolled():
    if not DATA_DIR.exists():
        print("등록된 사용자 없음.")
        return
    persons = [p.name for p in DATA_DIR.iterdir() if p.is_dir()]
    print(f"등록된 사용자 ({len(persons)}명):")
    for name in sorted(persons):
        count = len(list((DATA_DIR / name).glob("*.png")))
        print(f"  {name}: {count}장")
