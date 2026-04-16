"""
소설처럼 읽는 OpenCV
PART 05. 특징점과 매칭 | 챕터 05-4. 특징점 매칭

실행 방법:
    uv run python part05/05_4_matching.py
"""

import cv2
import numpy as np

def make_pair(base: np.ndarray):
    """원본과 약간 변형된 이미지 쌍 생성."""
    h, w = base.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), 15, 0.9)
    rotated = cv2.warpAffine(base, M, (w, h))
    return base, rotated

def main():
    template = np.zeros((300, 400, 3), dtype=np.uint8)
    cv2.putText(template, "MATCH", (30, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 3, (200, 200, 200), 6)
    cv2.circle(template, (320, 80), 40, (150, 200, 100), -1)

    img1, img2 = make_pair(template)
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=300)
    kp1, des1 = orb.detectAndCompute(g1, None)
    kp2, des2 = orb.detectAndCompute(g2, None)

    # BFMatcher (Brute-Force)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)

    # 상위 30개만 표시
    result = cv2.drawMatches(img1, kp1, img2, kp2, matches[:30], None,
                             flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    cv2.imwrite("part05/output_matching.png", result)
    print(f"총 매칭 수: {len(matches)}, 표시: 30")
    print(f"최소 거리: {matches[0].distance:.1f}, 최대 거리: {matches[-1].distance:.1f}")
    print("저장 완료: part05/output_matching.png")

if __name__ == "__main__":
    main()
