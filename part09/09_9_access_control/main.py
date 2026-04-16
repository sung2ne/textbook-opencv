"""
소설처럼 읽는 OpenCV
PART 09. 종합 프로젝트 | 챕터 09-9. 얼굴 인식 출입 통제 시스템

실행 방법:
    # 얼굴 등록
    uv run python part09/09_9_access_control/main.py enroll --name "홍길동"

    # 출입 확인
    uv run python part09/09_9_access_control/main.py verify
"""

import argparse
import sys

def main():
    parser = argparse.ArgumentParser(description="얼굴 인식 출입 통제 시스템")
    sub    = parser.add_subparsers(dest="command")

    enroll_p = sub.add_parser("enroll", help="얼굴 등록")
    enroll_p.add_argument("--name", required=True, help="등록할 사람 이름")
    enroll_p.add_argument("--samples", type=int, default=10, help="수집할 샘플 수")

    sub.add_parser("verify", help="출입 확인 (실시간)")
    sub.add_parser("list",   help="등록된 사용자 목록")

    args = parser.parse_args()

    if args.command == "enroll":
        from enroll import enroll_face
        enroll_face(args.name, args.samples)
    elif args.command == "verify":
        from face_recognizer import run_verification
        run_verification()
    elif args.command == "list":
        from face_recognizer import list_enrolled
        list_enrolled()
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
