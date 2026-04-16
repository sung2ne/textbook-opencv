"""
소설처럼 읽는 OpenCV
PART 03. 기하 변환 | 챕터 03-5. 리매핑 (Remap)

실행 방법:
    uv run python part03/03_5_remap.py
"""

import cv2
import numpy as np

def barrel_distortion_map(h: int, w: int, k: float = 0.3):
    """배럴(볼록) 왜곡 맵 생성."""
    cx, cy = w / 2, h / 2
    map_x = np.zeros((h, w), dtype=np.float32)
    map_y = np.zeros((h, w), dtype=np.float32)

    for y in range(h):
        for x in range(w):
            nx = (x - cx) / cx
            ny = (y - cy) / cy
            r = np.sqrt(nx ** 2 + ny ** 2)
            factor = 1 + k * r ** 2
            map_x[y, x] = nx / factor * cx + cx
            map_y[y, x] = ny / factor * cy + cy
    return map_x, map_y

def main():
    img = np.ones((300, 400, 3), dtype=np.uint8) * 240
    for i in range(0, 400, 40):
        cv2.line(img, (i, 0), (i, 300), (180, 180, 180), 1)
    for j in range(0, 300, 40):
        cv2.line(img, (0, j), (400, j), (180, 180, 180), 1)
    cv2.circle(img, (200, 150), 80, (80, 140, 220), 3)

    h, w = img.shape[:2]

    # 좌우 반전 맵 (remap으로 구현)
    map_x_flip = np.tile(np.arange(w - 1, -1, -1, dtype=np.float32), (h, 1))
    map_y_flip = np.tile(np.arange(h, dtype=np.float32).reshape(h, 1), (1, w))
    flipped = cv2.remap(img, map_x_flip, map_y_flip, cv2.INTER_LINEAR)

    # 배럴 왜곡
    map_x, map_y = barrel_distortion_map(h, w, k=0.4)
    distorted = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR)

    canvas = np.hstack([img, flipped, distorted])
    cv2.imwrite("part03/output_remap.png", canvas)
    print("저장 완료: part03/output_remap.png")

if __name__ == "__main__":
    main()
