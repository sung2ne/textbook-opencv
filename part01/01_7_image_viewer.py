"""
소설처럼 읽는 OpenCV
PART 01. OpenCV 기초 | 챕터 01-7. 미니 프로젝트: 이미지 뷰어

실행 방법:
    uv run python part01/01_7_image_viewer.py [이미지_경로]

키 조작:
    G  — 그레이스케일 전환
    R  — 좌우 반전
    +  — 확대
    -  — 축소
    Q  — 종료
"""

import sys
import cv2
import numpy as np

def resize_fit(img: np.ndarray, max_w: int = 800, max_h: int = 600) -> np.ndarray:
    """최대 크기를 초과하지 않도록 비율 유지 축소."""
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img

def main():
    # 인자가 없으면 테스트 이미지 생성
    if len(sys.argv) < 2:
        img = np.zeros((400, 600, 3), dtype=np.uint8)
        cv2.putText(img, "Sample Image", (100, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (100, 200, 255), 4)
        print("사용법: uv run python part01/01_7_image_viewer.py <이미지 경로>")
        print("테스트 이미지로 실행합니다.")
    else:
        img = cv2.imread(sys.argv[1])
        if img is None:
            print(f"이미지 로드 실패: {sys.argv[1]}")
            return

    gray_mode = False
    scale = 1.0

    while True:
        display = img.copy()

        if gray_mode:
            display = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
            display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)

        if scale != 1.0:
            h, w = display.shape[:2]
            display = cv2.resize(display, (int(w * scale), int(h * scale)),
                                 interpolation=cv2.INTER_LINEAR)

        display = resize_fit(display)

        cv2.imshow("Image Viewer  [G] Gray  [R] Flip  [+/-] Zoom  [Q] Quit", display)
        key = cv2.waitKey(0) & 0xFF

        if key == ord('q') or key == 27:   # Q 또는 ESC
            break
        elif key == ord('g'):
            gray_mode = not gray_mode
        elif key == ord('r'):
            img = cv2.flip(img, 1)
        elif key == ord('+') or key == ord('='):
            scale = min(scale * 1.2, 4.0)
        elif key == ord('-'):
            scale = max(scale / 1.2, 0.2)

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
