"""
소설처럼 읽는 OpenCV
PART 08. 딥러닝 연동 | 챕터 08-8. 미니 프로젝트: 마스크 착용 감지

실행 방법:
    uv run python part08/08_8_mask_detection.py

설명:
    얼굴 검출 → 마스크 착용 여부 분류 파이프라인.
    전통 CV(Haar) + 색상 분석으로 마스크를 근사 감지합니다.
    실제 배포 시에는 MobileNetV2 등 DNN 분류기를 사용하세요.
"""

import cv2
import numpy as np

def make_scene() -> np.ndarray:
    img = np.full((400, 600, 3), (180, 200, 220), dtype=np.uint8)

    # 마스크 미착용 얼굴
    cx = 150
    cv2.ellipse(img, (cx, 180), (70, 90), 0, 0, 360, (210, 180, 150), -1)
    cv2.circle (img, (cx - 22, 155), 9,  (50, 50, 80),  -1)
    cv2.circle (img, (cx + 22, 155), 9,  (50, 50, 80),  -1)
    cv2.ellipse(img, (cx, 220), (25, 12), 0, 0, 180, (120, 60, 60), 2)

    # 마스크 착용 얼굴 (코-입 부분 하늘색으로 덮기)
    cx2 = 450
    cv2.ellipse(img, (cx2, 180), (70, 90), 0, 0, 360, (210, 180, 150), -1)
    cv2.circle (img, (cx2 - 22, 155), 9, (50, 50, 80), -1)
    cv2.circle (img, (cx2 + 22, 155), 9, (50, 50, 80), -1)
    # 마스크 (파란색 천)
    mask_pts = np.array([[cx2 - 60, 185], [cx2 + 60, 185],
                          [cx2 + 55, 255], [cx2 - 55, 255]], dtype=np.int32)
    cv2.fillPoly(img, [mask_pts], (200, 160, 120))

    return img

def classify_mask(face_roi: np.ndarray) -> tuple[bool, float]:
    """얼굴 하단 영역의 색상으로 마스크 착용 여부를 근사 판단합니다."""
    h, w = face_roi.shape[:2]
    lower_half = face_roi[h // 2:, :]

    hsv = cv2.cvtColor(lower_half, cv2.COLOR_BGR2HSV)
    skin_mask  = cv2.inRange(hsv, np.array([0, 20, 70]),   np.array([25, 150, 255]))
    non_skin   = cv2.bitwise_not(skin_mask)

    total    = lower_half.size // 3
    non_skin_ratio = np.sum(non_skin > 0) / total
    has_mask = non_skin_ratio > 0.4
    return has_mask, non_skin_ratio

def main():
    scene   = make_scene()
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    gray  = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(50, 50))

    result = scene.copy()
    for x, y, w, h in faces:
        roi       = scene[y:y + h, x:x + w]
        has_mask, conf = classify_mask(roi)

        label = "MASK" if has_mask else "NO MASK"
        color = (0, 200, 0) if has_mask else (0, 0, 255)
        cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)
        cv2.putText(result, f"{label} ({conf:.2f})",
                    (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    print(f"검출 얼굴 수: {len(faces)}")
    canvas = np.hstack([scene, result])
    cv2.imwrite("part08/output_mask_detection.png", canvas)
    print("저장 완료: part08/output_mask_detection.png")

if __name__ == "__main__":
    main()
