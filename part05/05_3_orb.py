"""
소설처럼 읽는 OpenCV
PART 05. 특징점과 매칭 | 챕터 05-3. ORB 특징점

실행 방법:
    uv run python part05/05_3_orb.py
"""

import cv2
import numpy as np

def main():
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    cv2.putText(img, "ORB", (60, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 4, (200, 200, 200), 8)
    for i in range(0, 400, 30):
        cv2.line(img, (i, 0), (i, 300), (50, 50, 50), 1)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=500)
    keypoints, descriptors = orb.detectAndCompute(gray, None)

    result = cv2.drawKeypoints(img, keypoints, None,
                               color=(0, 255, 0),
                               flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    cv2.imwrite("part05/output_orb.png", result)
    print(f"ORB 특징점 수: {len(keypoints)}")
    if descriptors is not None:
        print(f"디스크립터 크기: {descriptors.shape}  (바이너리)")
    print("저장 완료: part05/output_orb.png")

if __name__ == "__main__":
    main()
