"""
소설처럼 읽는 OpenCV
PART 09. 종합 프로젝트 | 챕터 09-1. 명함 스캐너

실행 방법:
    uv run python part09/09_1_business_card_scanner.py [이미지_경로]

의존 라이브러리:
    pytesseract (OCR) — 시스템에 Tesseract 설치 필요

설명:
    원근 변환으로 명함을 정면 뷰로 보정한 뒤 OCR로 텍스트를 추출합니다.
"""

import sys
import cv2
import numpy as np

try:
    import pytesseract
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False

def order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1)
    rect[0], rect[2] = pts[np.argmin(s)], pts[np.argmax(s)]
    rect[1], rect[3] = pts[np.argmin(d)], pts[np.argmax(d)]
    return rect

def find_card(img: np.ndarray) -> np.ndarray | None:
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, None, iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        peri   = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    return None

def warp_card(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rect = order_points(pts)
    w = int(max(np.linalg.norm(rect[1] - rect[0]), np.linalg.norm(rect[2] - rect[3])))
    h = int(max(np.linalg.norm(rect[3] - rect[0]), np.linalg.norm(rect[2] - rect[1])))
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M   = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(img, M, (w, h))

def main():
    if len(sys.argv) > 1:
        img = cv2.imread(sys.argv[1])
    else:
        # 가상 명함 생성
        img = np.ones((400, 700, 3), dtype=np.uint8) * 250
        cv2.rectangle(img, (50, 80), (650, 320), (240, 240, 240), -1)
        cv2.rectangle(img, (50, 80), (650, 320), (100, 100, 100),  2)
        cv2.putText(img, "Hong Gildong",   (80, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (50, 50, 50),  2)
        cv2.putText(img, "Software Engineer", (80, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)
        cv2.putText(img, "hong@example.com", (80, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 1)
        print("가상 명함으로 실행합니다.")

    pts = find_card(img)
    if pts is not None:
        warped = warp_card(img, pts)
    else:
        warped = img.copy()

    if HAS_TESSERACT:
        text = pytesseract.image_to_string(warped, lang="eng")
        print("OCR 결과:")
        print(text.strip())
    else:
        print("pytesseract 미설치 — OCR 건너뜁니다.")

    cv2.imwrite("part09/output_business_card.png", warped)
    print("저장 완료: part09/output_business_card.png")

if __name__ == "__main__":
    main()
