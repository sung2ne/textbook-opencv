"""
소설처럼 읽는 OpenCV
PART 04. 특징 검출 | 챕터 04-8. 미니 프로젝트: 제품 결함 검출기

실행 방법:
    uv run python part04/04_8_defect_detector.py

설명:
    균일한 표면에서 결함(이물질, 긁힘, 구멍)을 검출합니다.
    배경 차분 + 컨투어 분석 기법을 사용합니다.
"""

import cv2
import numpy as np

def generate_product(h: int = 400, w: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """정상 표면과 결함이 있는 표면을 생성합니다."""
    normal  = np.full((h, w, 3), (210, 210, 210), dtype=np.uint8)
    defects = normal.copy()

    # 결함 추가
    cv2.circle   (defects, (150, 200), 12, (50, 50, 50), -1)    # 이물질
    cv2.circle   (defects, (350, 150), 8,  (50, 50, 50), -1)    # 이물질
    cv2.line     (defects, (200, 100), (280, 250), (60, 60, 60), 3)  # 긁힘
    cv2.ellipse  (defects, (400, 300), (20, 8), 45, 0, 360, (160, 160, 160), -1)  # 흠집
    return normal, defects

def detect_defects(normal: np.ndarray, defects: np.ndarray,
                   min_area: int = 30) -> tuple[np.ndarray, list]:
    """배경 차분으로 결함을 검출합니다."""
    diff  = cv2.absdiff(normal, defects)
    gray  = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    defect_list = [c for c in contours if cv2.contourArea(c) >= min_area]

    result = defects.copy()
    for cnt in defect_list:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(result, (x - 5, y - 5), (x + w + 5, y + h + 5), (0, 0, 255), 2)
        cv2.putText(result, "DEFECT", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return result, defect_list

def main():
    normal, defects = generate_product()
    result, found   = detect_defects(normal, defects)

    canvas = np.hstack([normal, defects, result])
    cv2.imwrite("part04/output_defect_detector.png", canvas)

    status = "불량" if found else "양품"
    print(f"검사 결과: {status}  (결함 {len(found)}개 검출)")
    print("저장 완료: part04/output_defect_detector.png")

if __name__ == "__main__":
    main()
