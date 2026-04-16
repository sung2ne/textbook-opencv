"""
소설처럼 읽는 OpenCV
PART 09. 종합 프로젝트 | 챕터 09-3. 제스처 게임 (가위바위보)

실행 방법:
    uv run python part09/09_3_gesture_game.py

설명:
    손 컨투어 분석 + 볼록 결함(convexity defect)으로
    펼쳐진 손가락 수를 세어 가위/바위/보를 인식합니다.
"""

import cv2
import numpy as np
import random

def count_fingers(hand_mask: np.ndarray) -> int:
    """볼록 결함으로 손가락 수를 셉니다."""
    contours, _ = cv2.findContours(hand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0

    cnt  = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(cnt, returnPoints=False)
    if hull is None or len(hull) < 3:
        return 0

    try:
        defects = cv2.convexityDefects(cnt, hull)
    except Exception:
        return 0

    if defects is None:
        return 0

    count = 0
    for d in defects:
        s, e, f, depth = d[0]
        start = tuple(cnt[s][0])
        end   = tuple(cnt[e][0])
        far   = tuple(cnt[f][0])

        a = np.linalg.norm(np.array(end) - np.array(start))
        b = np.linalg.norm(np.array(far) - np.array(start))
        c = np.linalg.norm(np.array(end) - np.array(far))

        angle = np.arccos(max(-1, min(1, (b ** 2 + c ** 2 - a ** 2) / (2 * b * c))))
        if angle < np.pi * 80 / 180 and depth > 1000:
            count += 1

    return min(count + 1, 5)  # 결함 수 + 1 = 손가락 수

def fingers_to_gesture(n: int) -> str:
    if n == 0:
        return "바위"
    elif n == 2:
        return "가위"
    elif n >= 4:
        return "보"
    return f"인식불가({n})"

def make_hand_mask(gesture: str) -> np.ndarray:
    """가위/바위/보에 해당하는 손 마스크 생성."""
    mask = np.zeros((400, 400), dtype=np.uint8)
    # 손바닥
    cv2.ellipse(mask, (200, 280), (90, 100), 0, 0, 360, 255, -1)

    if gesture == "보":
        for i, (cx, angle) in enumerate(zip(
            [120, 160, 200, 240, 280], [-20, -8, 0, 8, 20]
        )):
            M = cv2.getRotationMatrix2D((cx, 200), angle, 1.0)
            finger = np.zeros_like(mask)
            cv2.rectangle(finger, (cx - 18, 100), (cx + 18, 200), 255, -1)
            rotated = cv2.warpAffine(finger, M, mask.shape[::-1])
            mask = cv2.bitwise_or(mask, rotated)
    elif gesture == "가위":
        for cx in [160, 240]:
            cv2.rectangle(mask, (cx - 18, 100), (cx + 18, 200), 255, -1)
    return mask

def main():
    gestures   = ["바위", "가위", "보"]
    player_g   = random.choice(gestures)
    computer_g = random.choice(gestures)

    result_map = {
        ("바위", "가위"): "승리", ("가위", "보"): "승리", ("보", "바위"): "승리",
        ("가위", "바위"): "패배", ("보", "가위"): "패배", ("바위", "보"): "패배",
    }
    result = result_map.get((player_g, computer_g), "무승부")

    player_mask = make_hand_mask(player_g)
    comp_mask   = make_hand_mask(computer_g)

    canvas = np.hstack([
        cv2.cvtColor(player_mask, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(comp_mask,   cv2.COLOR_GRAY2BGR),
    ])
    cv2.putText(canvas, f"P:{player_g}  vs  C:{computer_g}  →  {result}",
                (20, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 200, 50), 2)

    cv2.imwrite("part09/output_gesture_game.png", canvas)
    print(f"플레이어: {player_g}  vs  컴퓨터: {computer_g}  →  {result}")
    print("저장 완료: part09/output_gesture_game.png")

if __name__ == "__main__":
    main()
