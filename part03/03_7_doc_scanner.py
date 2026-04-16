"""
소설처럼 읽는 OpenCV
PART 03. 기하 변환 | 챕터 03-7. 미니 프로젝트: 문서 스캐너

실행 방법:
    uv run python part03/03_7_doc_scanner.py [이미지_경로]

설명:
    사진 속 문서의 네 꼭짓점을 검출하여 원근 보정으로 정면 뷰로 변환합니다.
"""

import sys
import cv2
import numpy as np

def order_points(pts: np.ndarray) -> np.ndarray:
    """좌상, 우상, 우하, 좌하 순서로 정렬."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]   # 좌상
    rect[2] = pts[np.argmax(s)]   # 우하
    rect[1] = pts[np.argmin(d)]   # 우상
    rect[3] = pts[np.argmax(d)]   # 좌하
    return rect

def scan_document(img: np.ndarray) -> np.ndarray | None:
    """이미지에서 문서를 검출하여 투영 변환."""
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, None, iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    doc_pts = None
    for c in contours:
        peri   = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            doc_pts = approx.reshape(4, 2).astype(np.float32)
            break

    if doc_pts is None:
        return None

    rect = order_points(doc_pts)
    tl, tr, br, bl = rect

    w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))

    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M   = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(img, M, (w, h))

def main():
    if len(sys.argv) > 1:
        img = cv2.imread(sys.argv[1])
    else:
        # 테스트 이미지: 회전된 사각형 문서 시뮬레이션
        img = np.ones((600, 800, 3), dtype=np.uint8) * 180
        doc = np.zeros((400, 500, 3), dtype=np.uint8) + 240
        cv2.putText(doc, "Document", (80, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (50, 50, 50), 3)
        pts = np.float32([[0, 0], [500, 0], [500, 400], [0, 400]])
        dst_pts = np.float32([[100, 80], [680, 50], [720, 520], [60, 550]])
        M_sim = cv2.getPerspectiveTransform(pts, dst_pts)
        cv2.warpPerspective(doc, M_sim, (800, 600), img, flags=cv2.INTER_LINEAR)
        print("테스트 이미지로 실행합니다.")

    result = scan_document(img)
    if result is not None:
        cv2.imwrite("part03/output_doc_scanner.png", result)
        print(f"문서 스캔 완료: {result.shape} → part03/output_doc_scanner.png")
    else:
        print("문서 꼭짓점을 찾지 못했습니다.")

if __name__ == "__main__":
    main()
