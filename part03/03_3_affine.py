"""
소설처럼 읽는 OpenCV
PART 03. 기하 변환 | 챕터 03-3. 어파인 변환

실행 방법:
    uv run python part03/03_3_affine.py
"""

import cv2
import numpy as np

def main():
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    pts = np.array([[200, 50], [350, 250], [50, 250]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (100, 180, 240))
    cv2.putText(img, "Affine", (100, 290),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # 3점 매핑으로 어파인 행렬 계산
    src_pts = np.float32([[50, 50], [200, 50], [50, 200]])
    dst_pts = np.float32([[10, 100], [200, 50], [100, 250]])

    M = cv2.getAffineTransform(src_pts, dst_pts)
    h, w = img.shape[:2]
    warped = cv2.warpAffine(img, M, (w, h))

    # 이동
    tx, ty = 50, 30
    M_translate = np.float32([[1, 0, tx], [0, 1, ty]])
    translated = cv2.warpAffine(img, M_translate, (w, h))

    # 기울이기 (shear)
    shear_x = 0.3
    M_shear = np.float32([[1, shear_x, 0], [0, 1, 0]])
    sheared = cv2.warpAffine(img, M_shear, (w, h))

    canvas = np.hstack([img, warped, translated, sheared])
    cv2.imwrite("part03/output_affine.png", canvas)
    print("저장 완료: part03/output_affine.png")
    print(f"어파인 행렬:\n{M}")

if __name__ == "__main__":
    main()
