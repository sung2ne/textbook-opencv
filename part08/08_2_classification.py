"""
소설처럼 읽는 OpenCV
PART 08. 딥러닝 연동 | 챕터 08-2. 이미지 분류

실행 방법:
    uv run python part08/08_2_classification.py

의존 파일 (사전 다운로드 필요):
    models/squeezenet1.1.onnx
    models/synset_words.txt

다운로드:
    wget https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx
    -O models/squeezenet1.1.onnx
"""

import cv2
import numpy as np
from pathlib import Path

MODEL_PATH  = "models/squeezenet1.1.onnx"
LABELS_PATH = "models/synset_words.txt"

def load_labels(path: str) -> list[str]:
    if not Path(path).exists():
        return [f"class_{i}" for i in range(1000)]
    with open(path) as f:
        return [line.strip().split(" ", 1)[-1] for line in f]

def classify(img: np.ndarray, net: cv2.dnn.Net,
             labels: list[str], top_k: int = 5) -> list[tuple[float, str]]:
    blob = cv2.dnn.blobFromImage(img, scalefactor=1/255.0,
                                 size=(227, 227), mean=(0, 0, 0), swapRB=True)
    net.setInput(blob)
    out = net.forward()[0]
    idx = np.argsort(out)[::-1][:top_k]
    return [(float(out[i]), labels[i]) for i in idx]

def main():
    if not Path(MODEL_PATH).exists():
        print(f"모델 파일 없음: {MODEL_PATH}")
        print("위 주석의 다운로드 명령을 실행한 후 다시 시도하세요.")
        return

    net    = cv2.dnn.readNetFromONNX(MODEL_PATH)
    labels = load_labels(LABELS_PATH)

    img = cv2.imread("images/ex01_channels.png")
    if img is None:
        img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)

    results = classify(img, net, labels)
    print("분류 결과 (Top-5):")
    for score, label in results:
        print(f"  {score:.4f}  {label}")

if __name__ == "__main__":
    main()
