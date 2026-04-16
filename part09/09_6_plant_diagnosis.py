"""
소설처럼 읽는 OpenCV
PART 09. 종합 프로젝트 | 챕터 09-6. 식물 진단

실행 방법:
    uv run python part09/09_6_plant_diagnosis.py [이미지_경로]

설명:
    잎 이미지에서 HSV 색상 분석으로 건강/황변/갈변 비율을 계산하고
    건강 상태를 진단합니다.
"""

import sys
import cv2
import numpy as np

# HSV 기준 색상 범위
HEALTHY_RANGE  = (np.array([35,  60,  40]),  np.array([85,  255, 255]))  # 초록
YELLOW_RANGE   = (np.array([20,  60,  80]),  np.array([35,  255, 255]))  # 황변
BROWN_RANGE    = (np.array([5,   50,  40]),  np.array([20,  200, 160]))  # 갈변

def analyze_plant(img: np.ndarray) -> dict:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    healthy_mask = cv2.inRange(hsv, *HEALTHY_RANGE)
    yellow_mask  = cv2.inRange(hsv, *YELLOW_RANGE)
    brown_mask   = cv2.inRange(hsv, *BROWN_RANGE)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    leaf_fg = cv2.dilate(
        cv2.bitwise_or(cv2.bitwise_or(healthy_mask, yellow_mask), brown_mask),
        kernel
    )
    total = max(np.sum(leaf_fg > 0), 1)

    return {
        "healthy" : np.sum(healthy_mask > 0) / total,
        "yellow"  : np.sum(yellow_mask  > 0) / total,
        "brown"   : np.sum(brown_mask   > 0) / total,
        "masks"   : (healthy_mask, yellow_mask, brown_mask),
    }

def make_leaf_image() -> np.ndarray:
    img = np.full((400, 500, 3), (200, 230, 200), dtype=np.uint8)
    cv2.ellipse(img, (250, 200), (180, 150), 0, 0, 360, (60, 160, 60), -1)
    # 황변 부분
    cv2.ellipse(img, (350, 120), (60, 50), 30, 0, 360, (40, 200, 180), -1)
    # 갈변 부분
    cv2.ellipse(img, (150, 280), (50, 40), -20, 0, 360, (30, 80, 130), -1)
    return img

def main():
    if len(sys.argv) > 1:
        img = cv2.imread(sys.argv[1])
    else:
        img = make_leaf_image()
        print("가상 잎 이미지로 실행합니다.")

    result  = analyze_plant(img)
    healthy = result["healthy"]
    yellow  = result["yellow"]
    brown   = result["brown"]

    if healthy >= 0.7:
        status = "건강"
    elif yellow >= 0.3:
        status = "영양 부족 (황변)"
    elif brown >= 0.2:
        status = "병해 의심 (갈변)"
    else:
        status = "경계 관찰 필요"

    print(f"진단 결과: {status}")
    print(f"  건강: {healthy:.1%}  황변: {yellow:.1%}  갈변: {brown:.1%}")

    # 마스크 시각화
    vis = img.copy()
    vis[result["masks"][0] > 0] = (0, 200, 0)    # 초록
    vis[result["masks"][1] > 0] = (0, 200, 200)   # 노랑
    vis[result["masks"][2] > 0] = (0, 80, 160)    # 갈색

    cv2.putText(vis, status, (10, 380),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

    canvas = np.hstack([img, vis])
    cv2.imwrite("part09/output_plant_diagnosis.png", canvas)
    print("저장 완료: part09/output_plant_diagnosis.png")

if __name__ == "__main__":
    main()
