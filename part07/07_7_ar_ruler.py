"""
소설처럼 읽는 OpenCV
PART 07. 3D 비전 | 챕터 07-7. 미니 프로젝트: AR 자

실행 방법:
    uv run python part07/07_7_ar_ruler.py

설명:
    ArUco 마커 두 개를 검출하고, 마커 중심 간 거리를
    3D 공간에서 계산하여 화면에 표시합니다.
"""

import cv2
import numpy as np

MARKER_LENGTH = 50.0  # mm

def main():
    aruco_dict   = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    aruco_params = cv2.aruco.DetectorParameters()
    detector     = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    # 가상 카메라
    K    = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros(5)

    # 마커 두 개가 있는 씬 생성
    canvas = np.ones((480, 640, 3), dtype=np.uint8) * 220

    m0 = cv2.aruco.generateImageMarker(aruco_dict, 0, 120)
    m1 = cv2.aruco.generateImageMarker(aruco_dict, 1, 120)
    canvas[30:150, 30:150]   = cv2.cvtColor(m0, cv2.COLOR_GRAY2BGR)
    canvas[30:150, 490:610]  = cv2.cvtColor(m1, cv2.COLOR_GRAY2BGR)

    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)

    if ids is not None and len(ids) >= 2:
        obj_pts = np.array([
            [-MARKER_LENGTH / 2,  MARKER_LENGTH / 2, 0],
            [ MARKER_LENGTH / 2,  MARKER_LENGTH / 2, 0],
            [ MARKER_LENGTH / 2, -MARKER_LENGTH / 2, 0],
            [-MARKER_LENGTH / 2, -MARKER_LENGTH / 2, 0],
        ], dtype=np.float32)

        centers = []
        for corner in corners:
            _, rvec, tvec = cv2.solvePnP(obj_pts, corner[0], K, dist)
            centers.append(tvec.ravel())
            cv2.aruco.drawDetectedMarkers(canvas, [corner])

        dist_mm = np.linalg.norm(centers[0] - centers[1])
        midpoint = ((corners[0][0].mean(axis=0) + corners[1][0].mean(axis=0)) / 2).astype(int)

        # 두 마커 중심 연결선
        c0 = corners[0][0].mean(axis=0).astype(int)
        c1 = corners[1][0].mean(axis=0).astype(int)
        cv2.line(canvas, tuple(c0), tuple(c1), (0, 100, 255), 2)

        cv2.putText(canvas, f"{dist_mm:.1f} mm",
                    tuple(midpoint - np.array([40, -20])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2)
        print(f"마커 간 거리: {dist_mm:.1f} mm")
    else:
        print("마커 2개 검출 실패")

    cv2.imwrite("part07/output_ar_ruler.png", canvas)
    print("저장 완료: part07/output_ar_ruler.png")

if __name__ == "__main__":
    main()
