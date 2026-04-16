"""
소설처럼 읽는 OpenCV
PART 08. 딥러닝 연동 | 챕터 08-3. YOLO 객체 탐지

실행 방법:
    uv run python part08/08_3_yolo.py

의존 파일 (사전 다운로드 필요):
    models/yolov8n.onnx    — YOLOv8n (Ultralytics)

다운로드:
    pip install ultralytics
    python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx')"
    mv yolov8n.onnx models/
"""

import cv2
import numpy as np
from pathlib import Path

MODEL_PATH  = "models/yolov8n.onnx"
CONF_THRESH = 0.5
IOU_THRESH  = 0.45

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
]

def nms_boxes(boxes, scores, iou_thresh):
    indices = cv2.dnn.NMSBoxes(
        [list(map(int, b)) for b in boxes],
        scores, CONF_THRESH, iou_thresh,
    )
    return indices.flatten() if len(indices) > 0 else []

def main():
    if not Path(MODEL_PATH).exists():
        print(f"모델 없음: {MODEL_PATH}")
        print("위 주석의 다운로드 명령을 실행하세요.")
        return

    net = cv2.dnn.readNetFromONNX(MODEL_PATH)

    img  = cv2.imread("images/ex01_channels.png")
    if img is None:
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        cv2.putText(img, "Test Image", (100, 320),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (200, 200, 200), 3)

    h0, w0 = img.shape[:2]
    blob   = cv2.dnn.blobFromImage(img, 1 / 255.0, (640, 640), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(net.getUnconnectedOutLayersNames())

    print("YOLO 추론 완료")
    print(f"출력 shape: {outputs[0].shape}")
    print("후처리 로직은 교재 본문을 참고하세요.")

if __name__ == "__main__":
    main()
