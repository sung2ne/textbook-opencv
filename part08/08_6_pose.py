"""
소설처럼 읽는 OpenCV
PART 08. 딥러닝 연동 | 챕터 08-6. 포즈 추정 (Pose Estimation)

실행 방법:
    uv run python part08/08_6_pose.py

의존 파일:
    models/pose_iter_440000.caffemodel
    models/pose_deploy_linevec.prototxt

설명:
    OpenPose COCO 모델(17 키포인트) 기반 포즈 추정 파이프라인을 설명합니다.
    모델 파일이 없으면 키포인트 연결 구조만 출력합니다.
"""

import cv2
import numpy as np

KEYPOINTS = [
    "Nose", "Neck",
    "RShoulder", "RElbow", "RWrist",
    "LShoulder", "LElbow", "LWrist",
    "RHip", "RKnee", "RAnkle",
    "LHip", "LKnee", "LAnkle",
    "REye", "LEye", "REar", "LEar",
]

SKELETON = [
    (1, 0), (1, 2), (2, 3), (3, 4),    # 우측 팔
    (1, 5), (5, 6), (6, 7),             # 좌측 팔
    (1, 8), (8, 9), (9, 10),            # 우측 다리
    (1, 11), (11, 12), (12, 13),        # 좌측 다리
    (0, 14), (14, 16),                  # 우측 눈/귀
    (0, 15), (15, 17),                  # 좌측 눈/귀
]

def draw_skeleton(img: np.ndarray, keypoints: dict,
                  threshold: float = 0.1) -> np.ndarray:
    """키포인트와 스켈레톤을 이미지에 그립니다."""
    for pair in SKELETON:
        a, b = pair
        if a in keypoints and b in keypoints:
            ka, sa = keypoints[a]
            kb, sb = keypoints[b]
            if sa > threshold and sb > threshold:
                cv2.line(img, tuple(ka), tuple(kb), (0, 200, 100), 2)

    for idx, (pt, score) in keypoints.items():
        if score > threshold:
            cv2.circle(img, tuple(pt), 6, (0, 0, 255), -1)
            cv2.putText(img, KEYPOINTS[idx], (pt[0] + 5, pt[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
    return img

def main():
    print("포즈 추정 키포인트 구조:")
    for i, name in enumerate(KEYPOINTS):
        print(f"  {i:2d}: {name}")

    print(f"\n스켈레톤 연결: {len(SKELETON)}개 페어")

    # 가상 키포인트로 시각화
    img = np.full((480, 320, 3), (200, 200, 200), dtype=np.uint8)
    dummy_kp = {
        0: ([160, 60],  1.0),   # Nose
        1: ([160, 100], 1.0),   # Neck
        2: ([210, 120], 0.9),   # RShoulder
        3: ([230, 180], 0.9),   # RElbow
        4: ([240, 230], 0.8),   # RWrist
        5: ([110, 120], 0.9),   # LShoulder
        6: ([90,  180], 0.9),   # LElbow
        7: ([80,  230], 0.8),   # LWrist
        8: ([200, 240], 0.9),   # RHip
        9: ([205, 330], 0.9),   # RKnee
        10:([210, 420], 0.8),   # RAnkle
        11:([120, 240], 0.9),   # LHip
        12:([115, 330], 0.9),   # LKnee
        13:([110, 420], 0.8),   # LAnkle
    }
    draw_skeleton(img, dummy_kp)
    cv2.imwrite("part08/output_pose.png", img)
    print("저장 완료: part08/output_pose.png")

if __name__ == "__main__":
    main()
