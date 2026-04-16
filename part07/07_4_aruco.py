"""
소설처럼 읽는 OpenCV
PART 07. 3D 비전 | 챕터 07-4. ArUco 마커

실행 방법:
    uv run python part07/07_4_aruco.py
"""

import cv2
import numpy as np

def main():
    # ArUco 딕셔너리
    aruco_dict   = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    aruco_params = cv2.aruco.DetectorParameters()
    detector     = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    # 마커 생성
    canvas = np.ones((500, 700, 3), dtype=np.uint8) * 240
    marker_ids = [0, 5, 42, 100]
    positions  = [(20, 20), (200, 20), (20, 220), (200, 220)]

    for mid, (px, py) in zip(marker_ids, positions):
        marker_img = cv2.aruco.generateImageMarker(aruco_dict, mid, 150)
        canvas[py:py + 150, px:px + 150] = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)

    cv2.imwrite("part07/output_aruco_markers.png", canvas)

    # 마커 검출
    gray    = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    corners, ids, rejected = detector.detectMarkers(gray)

    result = canvas.copy()
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(result, corners, ids)
        print(f"검출된 마커 ID: {ids.ravel().tolist()}")
    else:
        print("마커 검출 실패")

    cv2.imwrite("part07/output_aruco_detected.png", result)
    print("저장 완료: part07/output_aruco_detected.png")

if __name__ == "__main__":
    main()
