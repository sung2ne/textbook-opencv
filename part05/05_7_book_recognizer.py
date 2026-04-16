"""
소설처럼 읽는 OpenCV
PART 05. 특징점과 매칭 | 챕터 05-7. 미니 프로젝트: 책 표지 인식기

실행 방법:
    uv run python part05/05_7_book_recognizer.py [표지_이미지] [장면_이미지]

설명:
    ORB 특징점 + FLANN 매칭 + RANSAC 호모그래피로
    장면 이미지에서 책 표지를 찾아 경계를 표시합니다.
"""

import sys
import cv2
import numpy as np

def recognize_cover(cover: np.ndarray, scene: np.ndarray,
                    min_match: int = 8) -> tuple[np.ndarray, bool]:
    orb = cv2.ORB_create(nfeatures=1000)
    kp1, des1 = orb.detectAndCompute(cv2.cvtColor(cover, cv2.COLOR_BGR2GRAY), None)
    kp2, des2 = orb.detectAndCompute(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), None)

    if des1 is None or des2 is None:
        return scene, False

    index_params  = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]

    if len(good) < min_match:
        return scene, False

    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)

    h, w = cover.shape[:2]
    corners   = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(corners, H)

    result = scene.copy()
    cv2.polylines(result, [np.int32(projected)], True, (0, 255, 0), 3)
    cv2.putText(result, "FOUND", tuple(np.int32(projected[0][0]) + np.array([5, -10])),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return result, True

def main():
    if len(sys.argv) >= 3:
        cover = cv2.imread(sys.argv[1])
        scene = cv2.imread(sys.argv[2])
    else:
        # 테스트 이미지 생성
        cover = np.ones((300, 200, 3), dtype=np.uint8) * 220
        cv2.putText(cover, "BOOK", (20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, (50, 80, 180), 5)
        cv2.rectangle(cover, (5, 5), (195, 295), (80, 80, 200), 3)

        scene = np.ones((400, 600, 3), dtype=np.uint8) * 180
        h, w  = cover.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), -10, 0.8)
        placed = cv2.warpAffine(cover, M, (w, h))
        scene[60:60 + h, 200:200 + w] = placed
        print("테스트 이미지로 실행합니다.")

    result, found = recognize_cover(cover, scene)
    print(f"인식 결과: {'성공' if found else '실패'}")
    cv2.imwrite("part05/output_book_recognizer.png", result)
    print("저장 완료: part05/output_book_recognizer.png")

if __name__ == "__main__":
    main()
