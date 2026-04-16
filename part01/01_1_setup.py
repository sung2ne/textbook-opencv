"""
소설처럼 읽는 OpenCV
PART 01. OpenCV 기초 | 챕터 01-1. uv 환경 설정

실행 방법:
    uv run python part01/01_1_setup.py
"""

import sys
import cv2
import numpy as np

def main():
    print("=" * 50)
    print("OpenCV 환경 정보")
    print("=" * 50)
    print(f"Python 버전  : {sys.version.split()[0]}")
    print(f"OpenCV 버전  : {cv2.__version__}")
    print(f"NumPy 버전   : {np.__version__}")
    print("=" * 50)
    print("환경 설정 완료.")

if __name__ == "__main__":
    main()
