"""
소설처럼 읽는 OpenCV
PART 05. 특징점과 매칭 | 챕터 05-5. 호모그래피

실행 방법:
    uv run python part05/05_5_homography.py
"""

import cv2
import numpy as np

def main():
    # 참조 이미지
    ref = np.ones((300, 400, 3), dtype=np.uint8) * 240
    cv2.putText(ref, "Reference", (60, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (50, 50, 50), 3)
    cv2.rectangle(ref, (10, 10), (390, 290), (100, 100, 200), 3)

    # 원근 왜곡된 쿼리 이미지 시뮬레이션
    h, w = ref.shape[:2]
    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_pts = np.float32([[40, 60], [w - 20, 20], [w - 10, h - 30], [30, h - 50]])
    M_warp  = cv2.getPerspectiveTransform(src_pts, dst_pts)
    query   = cv2.warpPerspective(ref, M_warp, (w, h))

    # ORB로 특징점 추출 및 매칭
    orb = cv2.ORB_create(nfeatures=500)
    kp1, des1 = orb.detectAndCompute(cv2.cvtColor(ref,   cv2.COLOR_BGR2GRAY), None)
    kp2, des2 = orb.detectAndCompute(cv2.cvtColor(query, cv2.COLOR_BGR2GRAY), None)

    bf      = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = bf.knnMatch(des1, des2, k=2)

    # Lowe's ratio test
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    print(f"좋은 매칭 수: {len(good)}")

    if len(good) >= 4:
        src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)

        # 참조 이미지 경계를 쿼리 이미지 위에 투영
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(corners, H)
        result = query.copy()
        cv2.polylines(result, [np.int32(projected)], True, (0, 255, 0), 3)
        canvas = np.hstack([ref, query, result])
    else:
        print("매칭이 부족합니다.")
        canvas = np.hstack([ref, query, query])

    cv2.imwrite("part05/output_homography.png", canvas)
    print("저장 완료: part05/output_homography.png")

if __name__ == "__main__":
    main()
