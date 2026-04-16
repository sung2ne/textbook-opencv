"""
소설처럼 읽는 OpenCV
PART 07. 3D 비전 | 챕터 07-6. 에피폴라 기하

실행 방법:
    uv run python part07/07_6_epipolar.py
"""

import cv2
import numpy as np

def draw_epilines(img1, img2, lines, pts1, pts2):
    """에피폴라 선과 대응점을 그립니다."""
    r, c = img1.shape[:2]
    img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)

    colors = [(np.random.randint(0, 255), np.random.randint(0, 255), np.random.randint(0, 255))
              for _ in range(len(lines))]

    for line, pt1, pt2, color in zip(lines, pts1, pts2, colors):
        a, b, cc = line.ravel()
        x0, y0 = 0, int(-cc / b) if b != 0 else 0
        x1, y1 = c, int(-(cc + a * c) / b) if b != 0 else 0
        cv2.line(img1, (x0, y0), (x1, y1), color, 1)
        cv2.circle(img1, tuple(pt1.astype(int)), 5, color, -1)
        cv2.circle(img2, tuple(pt2.astype(int)), 5, color, -1)

    return img1, img2

def main():
    # 가상 스테레오 이미지 쌍
    scene = np.zeros((400, 600), dtype=np.uint8)
    for pt in [(150, 100), (300, 200), (450, 150), (200, 300), (400, 320)]:
        cv2.circle(scene, pt, 20, 200, -1)

    img1 = scene.copy()
    M    = cv2.getRotationMatrix2D((300, 200), 5, 0.95)
    img2 = cv2.warpAffine(scene, M, (600, 400))

    # 특징점 매칭
    orb = cv2.ORB_create()
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    bf      = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)[:20]

    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

    # 기본 행렬 계산
    F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC)

    pts1 = pts1[mask.ravel() == 1]
    pts2 = pts2[mask.ravel() == 1]

    # 에피폴라 선
    lines1 = cv2.computeCorrespondEpilines(pts2.reshape(-1, 1, 2), 2, F).reshape(-1, 3)
    r1, r2 = draw_epilines(img1, img2, lines1, pts1, pts2)

    canvas = np.hstack([r1, r2])
    cv2.imwrite("part07/output_epipolar.png", canvas)
    print(f"기본 행렬:\n{F}")
    print("저장 완료: part07/output_epipolar.png")

if __name__ == "__main__":
    main()
