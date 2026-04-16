"""
소설처럼 읽는 OpenCV
PART 01. OpenCV 기초 | 챕터 01-2. 이미지 읽기/쓰기

실행 방법:
    uv run python part01/01_2_imread.py
"""

import cv2
import numpy as np

def main():
    # 테스트용 이미지 생성 (실제 교재에서는 파일 경로 사용)
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    img[:] = (200, 180, 160)  # 배경 색상
    cv2.putText(img, "Hello, OpenCV!", (60, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (50, 50, 200), 3)

    # 이미지 저장
    output_path = "part01/output_imread.png"
    cv2.imwrite(output_path, img)
    print(f"이미지 저장: {output_path}")

    # 이미지 읽기
    loaded = cv2.imread(output_path)
    if loaded is None:
        print("이미지 로드 실패")
        return

    print(f"이미지 크기  : {loaded.shape}")   # (height, width, channels)
    print(f"데이터 타입  : {loaded.dtype}")
    print(f"픽셀 값 범위 : {loaded.min()} ~ {loaded.max()}")

    # 그레이스케일로 읽기
    gray = cv2.imread(output_path, cv2.IMREAD_GRAYSCALE)
    print(f"그레이스케일 크기: {gray.shape}")

if __name__ == "__main__":
    main()
