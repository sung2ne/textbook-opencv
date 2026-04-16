"""
소설처럼 읽는 OpenCV
PART 01. OpenCV 기초 | 챕터 01-5. URL에서 이미지 읽기

실행 방법:
    uv run python part01/01_5_url_image.py
"""

import cv2
import numpy as np
import requests

# 공개 도메인 이미지 URL (Unsplash small)
IMAGE_URL = "https://picsum.photos/400/300"

def load_image_from_url(url: str) -> np.ndarray:
    """URL에서 이미지를 내려받아 OpenCV ndarray로 반환합니다."""
    response = requests.get(url, timeout=10)
    response.raise_for_status()

    # bytes → numpy array → BGR 이미지
    img_array = np.frombuffer(response.content, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    return img

def main():
    print(f"URL 이미지 다운로드: {IMAGE_URL}")
    img = load_image_from_url(IMAGE_URL)

    if img is None:
        print("이미지 디코딩 실패")
        return

    print(f"이미지 크기: {img.shape}")

    # 그레이스케일 변환
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 결과 저장
    cv2.imwrite("part01/output_url_color.png", img)
    cv2.imwrite("part01/output_url_gray.png", gray)
    print("저장 완료: output_url_color.png, output_url_gray.png")

if __name__ == "__main__":
    main()
