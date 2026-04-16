"""
소설처럼 읽는 OpenCV
PART 09. 종합 프로젝트 | 챕터 09-8. QR 코드 스캐너

실행 방법:
    uv run python part09/09_8_qr_scanner.py [이미지_경로]

설명:
    OpenCV 내장 QRCodeDetector로 QR 코드를 검출 및 디코딩합니다.
    생성에는 별도 라이브러리(qrcode)가 필요합니다.
"""

import sys
import cv2
import numpy as np

try:
    import qrcode
    HAS_QRCODE = True
except ImportError:
    HAS_QRCODE = False

def generate_qr(data: str, size: int = 300) -> np.ndarray:
    """QR 코드 이미지 생성 (qrcode 라이브러리 필요)."""
    qr  = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_H)
    qr.add_data(data)
    qr.make(fit=True)
    pil_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    arr = np.array(pil_img)
    return cv2.cvtColor(cv2.resize(arr, (size, size)), cv2.COLOR_RGB2BGR)

def scan_qr(img: np.ndarray) -> tuple[str | None, np.ndarray | None]:
    """QR 코드를 검출하고 데이터를 반환합니다."""
    detector = cv2.QRCodeDetector()
    data, points, _ = detector.detectAndDecode(img)
    return (data if data else None), points

def main():
    if len(sys.argv) > 1:
        img = cv2.imread(sys.argv[1])
    elif HAS_QRCODE:
        img = generate_qr("https://text.ibetter.kr/books/opencv")
        print("QR 코드 생성: https://text.ibetter.kr/books/opencv")
    else:
        print("qrcode 라이브러리 없음. 설치: uv add qrcode[pil]")
        return

    data, points = scan_qr(img)
    result = img.copy()

    if data:
        print(f"QR 데이터: {data}")
        if points is not None:
            pts = points.astype(int).reshape((-1, 1, 2))
            cv2.polylines(result, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
        cv2.putText(result, data[:40], (10, img.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
    else:
        print("QR 코드 검출 실패")

    cv2.imwrite("part09/output_qr_scanner.png", result)
    print("저장 완료: part09/output_qr_scanner.png")

if __name__ == "__main__":
    main()
