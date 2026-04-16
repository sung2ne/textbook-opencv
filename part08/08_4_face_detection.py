"""
소설처럼 읽는 OpenCV
PART 08. 딥러닝 연동 | 챕터 08-4. 얼굴 검출

실행 방법:
    uv run python part08/08_4_face_detection.py

설명:
    Haar Cascade (내장) 와 DNN 기반 얼굴 검출을 비교합니다.
    DNN 모델은 별도 다운로드 필요합니다.
"""

import cv2
import numpy as np

def make_face_image() -> np.ndarray:
    """얼굴처럼 생긴 합성 이미지."""
    img = np.full((400, 600, 3), (180, 200, 220), dtype=np.uint8)
    for cx in [150, 450]:
        cv2.ellipse(img, (cx, 180), (80, 100), 0, 0, 360, (210, 180, 150), -1)  # 얼굴
        cv2.circle (img, (cx - 25, 155), 10,  (50, 50, 80),  -1)  # 왼 눈
        cv2.circle (img, (cx + 25, 155), 10,  (50, 50, 80),  -1)  # 오른 눈
        cv2.ellipse(img, (cx, 195), (15, 8), 0, 0, 180, (150, 80, 80), 2)  # 코
        cv2.ellipse(img, (cx, 225), (30, 15), 0, 0, 180, (120, 60, 60), 3)  # 입
    return img

def detect_haar(img: np.ndarray) -> list[tuple]:
    """Haar Cascade 얼굴 검출 (내장 모델 사용)."""
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30))
    return faces.tolist() if len(faces) > 0 else []

def main():
    img   = make_face_image()
    faces = detect_haar(img)

    result = img.copy()
    for x, y, w, h in faces:
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(result, "Face", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    print(f"Haar 검출 얼굴 수: {len(faces)}")

    canvas = np.hstack([img, result])
    cv2.imwrite("part08/output_face_detection.png", canvas)
    print("저장 완료: part08/output_face_detection.png")

if __name__ == "__main__":
    main()
