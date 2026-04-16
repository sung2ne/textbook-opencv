"""
소설처럼 읽는 OpenCV
PART 03. 기하 변환 | 챕터 03-4. 원근 변환 (Perspective)

실행 방법:
    uv run python part03/03_4_perspective.py
"""

import cv2
import numpy as np

def main():
    # 격자 패턴 이미지 생성 (문서 스캔 시뮬레이션)
    img = np.ones((400, 500, 3), dtype=np.uint8) * 240
    for i in range(0, 500, 50):
        cv2.line(img, (i, 0), (i, 400), (200, 200, 200), 1)
    for j in range(0, 400, 50):
        cv2.line(img, (0, j), (500, j), (200, 200, 200), 1)
    cv2.putText(img, "DOCUMENT", (140, 210),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (80, 80, 200), 3)

    # 원근 왜곡 시뮬레이션 (사다리꼴로 변환)
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[50, 80], [w - 50, 30], [w - 20, h - 20], [20, h - 50]])

    M_warp   = cv2.getPerspectiveTransform(src, dst)
    warped   = cv2.warpPerspective(img, M_warp, (w, h))

    # 역변환으로 원상복구
    M_unwarp = cv2.getPerspectiveTransform(dst, src)
    unwarped = cv2.warpPerspective(warped, M_unwarp, (w, h))

    canvas = np.hstack([img, warped, unwarped])
    cv2.imwrite("part03/output_perspective.png", canvas)
    print("저장 완료: part03/output_perspective.png")

if __name__ == "__main__":
    main()
