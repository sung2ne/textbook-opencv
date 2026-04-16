# 소설처럼 읽는 OpenCV

**소설처럼 읽는 OpenCV** 교재의 예제 코드 저장소입니다.

교재 전체 내용은 아래 링크에서 확인할 수 있습니다.

- 교재: [https://text.ibetter.kr/books/opencv](https://text.ibetter.kr/books/opencv)

---

## 실행 환경

| 항목 | 버전 |
|------|------|
| Python | 3.11 이상 |
| OpenCV | 4.8.0 이상 |
| NumPy | 1.26.0 이상 |
| 패키지 매니저 | [uv](https://docs.astral.sh/uv/) |

---

## 시작하기

### 1. uv 설치

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. 저장소 클론

```bash
git clone https://github.com/sung2ne/textbook-opencv.git
cd textbook-opencv
```

### 3. 예제 실행

```bash
# 예제 파일 직접 실행 (uv가 의존성 자동 설치)
uv run python part01/01_2_imread.py
uv run python part04/04_1_canny.py
```

---

## 구성

| 폴더 | 주제 |
|------|------|
| `part01/` | OpenCV 기초: 설치, 이미지 입출력, NumPy, 채널, URL 이미지, 도형 그리기 |
| `part02/` | 색상과 화질: 색 공간, 히스토그램, 밝기/대비, 필터, 모폴로지, 이진화 |
| `part03/` | 기하 변환: 크기 조정, 반전/회전, 어파인, 원근, 리매핑, LUT |
| `part04/` | 특징 검출: Canny 엣지, 컨투어, 컨투어 분석, 허프 변환, HSV 마스킹, Watershed, GrabCut |
| `part05/` | 특징점과 매칭: 코너 검출, SIFT, ORB, 매칭, 호모그래피, 스티칭 |
| `part06/` | 영상 처리: 비디오 입출력, 프레임 차분, 배경 제거, 광학 흐름, 추적, 스레드 캡처 |
| `part07/` | 3D 비전: 카메라 모델, 캘리브레이션, 스테레오, ArUco, solvePnP, 에피폴라 |
| `part08/` | 딥러닝 연동: DNN 기초, 분류, YOLO, 얼굴 검출, 세그멘테이션, 포즈, 초해상도 |
| `part09/` | 종합 프로젝트: 명함 스캐너, 주차 관리, 제스처 게임, 번호판, 얼굴 모자이크, 식물 진단, CCTV 뷰어, QR 스캐너, 출입 통제 |

---

## 라이선스

이 저장소의 예제 코드는 교육 목적으로 자유롭게 사용할 수 있습니다.
