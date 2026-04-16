"""
소설처럼 읽는 OpenCV
PART 08. 딥러닝 연동 | 챕터 08-1. cv2.dnn 기초

실행 방법:
    uv run python part08/08_1_dnn_basic.py

설명:
    cv2.dnn 모듈의 기본 사용법을 설명합니다.
    실제 추론에는 .onnx / .pb / .caffemodel 등의 모델 파일이 필요합니다.
"""

import cv2
import numpy as np

def preprocess(img: np.ndarray,
               size: tuple[int, int] = (224, 224),
               mean: tuple = (104, 117, 123),
               scale: float = 1.0) -> np.ndarray:
    """이미지를 DNN 입력 blob으로 변환합니다."""
    blob = cv2.dnn.blobFromImage(
        img,
        scalefactor=scale,
        size=size,
        mean=mean,
        swapRB=True,   # BGR → RGB
        crop=False,
    )
    return blob

def main():
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    img[:] = (120, 180, 100)
    cv2.circle(img, (200, 150), 80, (220, 100, 50), -1)

    blob = preprocess(img)
    print(f"입력 이미지 shape: {img.shape}")
    print(f"blob shape: {blob.shape}   (N, C, H, W)")
    print(f"blob dtype: {blob.dtype}")
    print(f"blob 값 범위: {blob.min():.2f} ~ {blob.max():.2f}")

    # 지원 백엔드 / 타겟 목록 출력
    print("\n사용 가능한 백엔드:")
    for name, val in [
        ("DEFAULT", cv2.dnn.DNN_BACKEND_DEFAULT),
        ("OPENCV",  cv2.dnn.DNN_BACKEND_OPENCV),
        ("CUDA",    cv2.dnn.DNN_BACKEND_CUDA),
    ]:
        print(f"  {name}: {val}")

    print("\n사용 가능한 타겟:")
    for name, val in [
        ("CPU",  cv2.dnn.DNN_TARGET_CPU),
        ("CUDA", cv2.dnn.DNN_TARGET_CUDA),
        ("OPENCL", cv2.dnn.DNN_TARGET_OPENCL),
    ]:
        print(f"  {name}: {val}")

    # 실제 모델 로드 예시 (파일 없으면 건너뜀)
    model_path = "models/model.onnx"
    try:
        net = cv2.dnn.readNetFromONNX(model_path)
        net.setInput(blob)
        output = net.forward()
        print(f"추론 결과 shape: {output.shape}")
    except Exception:
        print(f"\n(모델 파일 없음: {model_path}  — 실제 사용 시 다운로드 필요)")

if __name__ == "__main__":
    main()
