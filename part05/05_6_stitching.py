"""
소설처럼 읽는 OpenCV
PART 05. 특징점과 매칭 | 챕터 05-6. 이미지 스티칭 (파노라마)

실행 방법:
    uv run python part05/05_6_stitching.py
"""

import cv2
import numpy as np

def make_scene_tiles():
    """겹치는 세 장의 이미지 타일 생성."""
    full = np.zeros((400, 900, 3), dtype=np.uint8)
    for x in range(0, 900, 60):
        cv2.line(full, (x, 0), (x, 400), (40, 40, 40), 1)
    for y in range(0, 400, 60):
        cv2.line(full, (0, y), (900, y), (40, 40, 40), 1)
    cv2.circle(full,    (200, 200), 80,  (100, 180, 240), -1)
    cv2.rectangle(full, (400, 100), (600, 300), (200, 140, 80), -1)
    cv2.circle(full,    (750, 200), 60,  (80, 200, 120),  -1)

    img1 = full[:, 0:400]
    img2 = full[:, 250:650]
    img3 = full[:, 500:900]
    return [img1, img2, img3]

def main():
    images = make_scene_tiles()
    for i, img in enumerate(images):
        cv2.imwrite(f"part05/tile_{i}.png", img)

    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    status, panorama = stitcher.stitch(images)

    if status == cv2.Stitcher_OK:
        cv2.imwrite("part05/output_stitching.png", panorama)
        print(f"파노라마 생성 완료: {panorama.shape}")
        print("저장 완료: part05/output_stitching.png")
    else:
        error_map = {
            cv2.Stitcher_ERR_NEED_MORE_IMGS     : "이미지 부족",
            cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "호모그래피 추정 실패",
            cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "카메라 파라미터 조정 실패",
        }
        print(f"스티칭 실패: {error_map.get(status, f'code={status}')}")

if __name__ == "__main__":
    main()
