"""
소설처럼 읽는 OpenCV
PART 09. 종합 프로젝트 | 챕터 09-5. 얼굴 모자이크 (프라이버시 보호)

실행 방법:
    uv run python part09/09_5_face_mosaic.py [이미지_경로]

설명:
    Haar Cascade로 얼굴을 검출하고 픽셀화(모자이크) 처리합니다.
"""

import sys
import cv2
import numpy as np

def mosaic(img: np.ndarray, x: int, y: int, w: int, h: int,
           block: int = 15) -> np.ndarray:
    """ROI를 모자이크 처리합니다."""
    result = img.copy()
    roi    = result[y:y + h, x:x + w]
    small  = cv2.resize(roi, (max(1, w // block), max(1, h // block)),
                        interpolation=cv2.INTER_LINEAR)
    mosaic_roi = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    result[y:y + h, x:x + w] = mosaic_roi
    return result

def make_scene():
    img = np.full((400, 600, 3), (180, 200, 210), dtype=np.uint8)
    for cx in [150, 450]:
        cv2.ellipse(img, (cx, 180), (70, 90), 0, 0, 360, (210, 180, 150), -1)
        cv2.circle (img, (cx - 22, 155), 9,  (50, 50, 80),  -1)
        cv2.circle (img, (cx + 22, 155), 9,  (50, 50, 80),  -1)
        cv2.ellipse(img, (cx, 220), (25, 12), 0, 0, 180, (120, 60, 60), 2)
    return img

def main():
    if len(sys.argv) > 1:
        img = cv2.imread(sys.argv[1])
    else:
        img = make_scene()
        print("가상 이미지로 실행합니다.")

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)

    result = img.copy()
    for x, y, w, h in faces:
        result = mosaic(result, x, y, w, h, block=12)

    print(f"모자이크 처리 얼굴 수: {len(faces)}")
    canvas = np.hstack([img, result])
    cv2.imwrite("part09/output_face_mosaic.png", canvas)
    print("저장 완료: part09/output_face_mosaic.png")

if __name__ == "__main__":
    main()
