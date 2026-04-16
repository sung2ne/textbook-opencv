"""
소설처럼 읽는 OpenCV
PART 09. 종합 프로젝트 | 09-9. 출입 통제 — 로깅 모듈

설명:
    출입 이벤트를 CSV 파일에 기록합니다.
"""

import csv
from datetime import datetime
from pathlib import Path

LOG_PATH = Path(__file__).parent / "access_log.csv"

class AccessLogger:
    def __init__(self, path: Path = LOG_PATH):
        self.path = path
        if not path.exists():
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "name", "result"])

    def log(self, name: str, result: str):
        """
        Args:
            name  : 인식된 사람 이름 (또는 "Unknown")
            result: "granted" 또는 "denied"
        """
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([ts, name, result])

    def recent(self, n: int = 10) -> list[dict]:
        """최근 n개 로그를 반환합니다."""
        if not self.path.exists():
            return []
        with open(self.path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return rows[-n:]
