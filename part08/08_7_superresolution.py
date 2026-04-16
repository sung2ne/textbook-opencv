"""
소설처럼 읽는 OpenCV
PART 08. 딥러닝 연동 | 챕터 08-7. 초해상도 (Super-Resolution)

실행 방법:
    uv run python part08/08_7_superresolution.py

의존 파일:
    models/ESPCN_x4.pb   — OpenCV DNN_SUPERRES 모듈용 모델

다운로드:
    wget https://github.com/fannymonori/TF-ESPCN/raw/master/export/ESPCN_x4.pb
    -O models/ESPCN_x4.pb
"""

import cv2
import numpy as np
from pathlib import Path

MODEL_PATH  = "models/ESPCN_x4.pb"
SCALE       = 4

def bicubic_upscale(img: np.ndarray, scale: int) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

def main():
    # 테스트 이미지 (저해상도)
    original = np.zeros((80, 80, 3), dtype=np.uint8)
    cv2.circle(original, (40, 40), 30, (80, 180, 240), -1)
    cv2.putText(original, "SR", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    bicubic = bicubic_upscale(original, SCALE)

    if Path(MODEL_PATH).exists():
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(MODEL_PATH)
        sr.setModel("espcn", SCALE)
        upscaled = sr.upsample(original)
        print(f"초해상도 업스케일: {original.shape} → {upscaled.shape}")
        canvas = np.hstack([bicubic, upscaled])
    else:
        print(f"모델 없음: {MODEL_PATH}  — Bicubic 결과만 출력합니다.")
        canvas = bicubic

    cv2.imwrite("part08/output_superresolution.png", canvas)
    print("저장 완료: part08/output_superresolution.png")

if __name__ == "__main__":
    main()
