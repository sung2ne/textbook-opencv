"""
소설처럼 읽는 OpenCV
PART 02. 색상과 화질 | 챕터 02-7. 미니 프로젝트: 사진 복원

실행 방법:
    uv run python part02/02_7_photo_restore.py

설명:
    노이즈가 있고 어두운 이미지를 CLAHE + 미디언 블러 파이프라인으로 복원합니다.
"""

import cv2
import numpy as np

def restore_photo(img: np.ndarray) -> np.ndarray:
    """CLAHE 대비 향상 + 미디언 블러 노이즈 제거."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)

    lab_eq = cv2.merge([l_eq, a, b])
    restored = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
    restored = cv2.medianBlur(restored, 3)
    return restored

def simulate_damaged(img: np.ndarray) -> np.ndarray:
    """이미지 손상 시뮬레이션: 어둡게 + 노이즈."""
    darkened = (img * 0.4).astype(np.uint8)
    noise = np.random.randint(-30, 30, darkened.shape, dtype=np.int16)
    noisy = np.clip(darkened.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return noisy

def main():
    # 원본 이미지 생성
    original = np.zeros((300, 400, 3), dtype=np.uint8)
    original[50:250, 50:350] = (180, 140, 100)
    cv2.circle(original, (200, 150), 60, (80, 200, 160), -1)
    cv2.putText(original, "Original", (100, 290),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    damaged  = simulate_damaged(original)
    restored = restore_photo(damaged)

    canvas = np.hstack([original, damaged, restored])
    cv2.imwrite("part02/output_photo_restore.png", canvas)
    print("저장 완료: part02/output_photo_restore.png")
    print(f"원본 평균 밝기  : {original.mean():.1f}")
    print(f"손상 평균 밝기  : {damaged.mean():.1f}")
    print(f"복원 평균 밝기  : {restored.mean():.1f}")

if __name__ == "__main__":
    main()
