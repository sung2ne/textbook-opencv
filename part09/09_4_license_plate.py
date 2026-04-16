"""
소설처럼 읽는 OpenCV
PART 09. 종합 프로젝트 | 챕터 09-4. 번호판 인식

실행 방법:
    uv run python part09/09_4_license_plate.py [이미지_경로]

의존 라이브러리:
    pytesseract — Tesseract OCR

설명:
    엣지 + 컨투어로 번호판 영역을 후보 검출하고,
    이진화 + OCR로 텍스트를 읽습니다.
"""

import sys
import cv2
import numpy as np

try:
    import pytesseract
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False

def make_plate_scene() -> np.ndarray:
    """번호판이 있는 가상 차량 이미지."""
    img = np.full((400, 600, 3), (150, 150, 160), dtype=np.uint8)
    # 차체
    cv2.rectangle(img, (50, 100), (550, 380), (80, 80, 100), -1)
    # 번호판
    cv2.rectangle(img, (200, 290), (400, 360), (230, 230, 230), -1)
    cv2.rectangle(img, (200, 290), (400, 360), (50, 50, 50), 2)
    cv2.putText(img, "12가 3456", (210, 345),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    return img

def find_plate(img: np.ndarray) -> np.ndarray | None:
    """번호판 후보 영역 검출."""
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 200)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates  = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        ar = w / (h + 1e-6)
        if 2.5 <= ar <= 5.5 and w > 60 and h > 20:
            candidates.append((cv2.contourArea(cnt), (x, y, w, h)))

    if not candidates:
        return None

    _, (x, y, w, h) = max(candidates, key=lambda t: t[0])
    return img[y:y + h, x:x + w]

def main():
    if len(sys.argv) > 1:
        img = cv2.imread(sys.argv[1])
    else:
        img = make_plate_scene()
        print("가상 이미지로 실행합니다.")

    plate = find_plate(img)
    if plate is None:
        print("번호판 영역을 찾지 못했습니다.")
        return

    # OCR 전처리
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if HAS_TESSERACT:
        config = "--psm 7 --oem 3"
        text   = pytesseract.image_to_string(thresh, lang="kor+eng", config=config)
        print(f"번호판 OCR: {text.strip()}")
    else:
        print("pytesseract 미설치")

    cv2.imwrite("part09/output_license_plate.png",
                np.hstack([plate, cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)]))
    print("저장 완료: part09/output_license_plate.png")

if __name__ == "__main__":
    main()
