"""
소설처럼 읽는 OpenCV
PART 05. 특징점과 매칭 | 챕터 05-2. SIFT 특징점

실행 방법:
    uv run python part05/05_2_sift.py
"""

import cv2
import numpy as np

def main():
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    cv2.putText(img, "SIFT", (50, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 4, (200, 200, 200), 8)
    cv2.rectangle(img, (10, 10), (390, 290), (150, 150, 150), 2)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # SIFT 생성 (opencv-contrib-python 또는 opencv-python>=4.4 필요)
    sift = cv2.SIFT_create(nfeatures=100)
    keypoints, descriptors = sift.detectAndCompute(gray, None)

    result = cv2.drawKeypoints(img, keypoints, None,
                               flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    cv2.imwrite("part05/output_sift.png", result)
    print(f"SIFT 특징점 수: {len(keypoints)}")
    if descriptors is not None:
        print(f"디스크립터 크기: {descriptors.shape}")
    print("저장 완료: part05/output_sift.png")

if __name__ == "__main__":
    main()
