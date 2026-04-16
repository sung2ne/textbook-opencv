"""
소설처럼 읽는 OpenCV
PART 03. 기하 변환 | 챕터 03-2. 반전과 회전

실행 방법:
    uv run python part03/03_2_flip_rotate.py
"""

import cv2
import numpy as np

def main():
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    cv2.putText(img, "FLIP/ROT", (30, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (200, 150, 80), 3)
    cv2.arrowedLine(img, (20, 170), (280, 170), (80, 200, 80), 2)

    # 반전
    flip_h  = cv2.flip(img, 1)   # 좌우
    flip_v  = cv2.flip(img, 0)   # 상하
    flip_hv = cv2.flip(img, -1)  # 동시

    # 회전 (중심 기준)
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2

    M_90  = cv2.getRotationMatrix2D((cx, cy), 90, 1.0)
    M_180 = cv2.getRotationMatrix2D((cx, cy), 180, 1.0)
    M_30  = cv2.getRotationMatrix2D((cx, cy), 30, 1.0)

    rot_90  = cv2.warpAffine(img, M_90, (w, h))
    rot_180 = cv2.warpAffine(img, M_180, (w, h))
    rot_30  = cv2.warpAffine(img, M_30, (w, h))

    row1 = np.hstack([img, flip_h, flip_v, flip_hv])
    row2 = np.hstack([rot_90, rot_180, rot_30, img])

    # row2를 row1 크기에 맞게 조정
    canvas = np.vstack([row1, row2])
    cv2.imwrite("part03/output_flip_rotate.png", canvas)
    print("저장 완료: part03/output_flip_rotate.png")

if __name__ == "__main__":
    main()
