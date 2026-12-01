"""두 중고 도서 CSV 파일의 구조를 메모리 효율적으로 확인합니다."""

import json
import numbers
import sqlite3
import tempfile
from decimal import Decimal
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"
CSV_FILES = ("bestseller_240718.csv", "usedproduct_240718.csv")
CHUNK_SIZE = 10_000


def detect_encoding(file_path):
    """파일의 앞부분을 확인해 UTF-8 또는 CP949 인코딩을 선택합니다."""
    with file_path.open("rb") as file:
        sample = file.read(65_536)

    # 마지막 줄은 인코딩 문자의 중간에서 잘렸을 수 있으므로 검사에서 제외합니다.
    complete_lines = sample.rsplit(b"\n", 1)[0]
    try:
        complete_lines.decode("utf-8-sig")
        return "utf-8-sig"
    except UnicodeDecodeError:
        try:
            complete_lines.decode("cp949")
            return "cp949"
        except UnicodeDecodeError as error:
            raise UnicodeError(
                f"{file_path.name} 파일의 인코딩을 UTF-8 또는 CP949로 읽을 수 없습니다."
            ) from error


def normalize_value(value):
    """청크마다 달라질 수 있는 숫자 자료형을 같은 형식으로 정리합니다."""
    if pd.isna(value):
        return ["missing", ""]
    if isinstance(value, str):
        return ["text", value]
    if isinstance(value, bool):
        return ["boolean", str(value)]
    if isinstance(value, numbers.Number):
        return ["number", str(Decimal(str(value)).normalize())]
    return [type(value).__name__, str(value)]


def serialize_row(row):
    """행 전체를 충돌 없는 JSON 바이트 키로 변환합니다."""
    normalized_row = [normalize_value(value) for value in row]
    return json.dumps(
        normalized_row, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def inspect_csv(file_path):
    """청크 단위로 CSV를 읽고 요청된 데이터 정보를 출력합니다."""
    encoding = detect_encoding(file_path)
    columns = list(pd.read_csv(file_path, nrows=0, encoding=encoding).columns)
    row_count = 0
    null_counts = {column: 0 for column in columns}
    observed_dtypes = {column: set() for column in columns}
    first_rows = pd.DataFrame(columns=columns)
    duplicate_count = 0

    # 전체 행을 메모리에 보관하지 않고, 임시 디스크 데이터베이스에서 중복을 확인합니다.
    with tempfile.TemporaryDirectory(prefix="inspect_data_") as temp_dir:
        database_path = Path(temp_dir) / "seen_rows.sqlite3"
        connection = sqlite3.connect(database_path)
        try:
            connection.execute("PRAGMA journal_mode = OFF")
            connection.execute("PRAGMA synchronous = OFF")
            connection.execute(
                "CREATE TABLE seen_rows (row_data BLOB PRIMARY KEY) WITHOUT ROWID"
            )

            chunks = pd.read_csv(
                file_path,
                chunksize=CHUNK_SIZE,
                encoding=encoding,
            )
            for chunk in chunks:
                if row_count == 0:
                    first_rows = chunk.head(5).copy()

                row_count += len(chunk)
                for column in columns:
                    null_counts[column] += int(chunk[column].isna().sum())
                    observed_dtypes[column].add(str(chunk[column].dtype))

                changes_before = connection.total_changes
                connection.executemany(
                    "INSERT OR IGNORE INTO seen_rows (row_data) VALUES (?)",
                    (
                        (sqlite3.Binary(serialize_row(row)),)
                        for row in chunk.itertuples(index=False, name=None)
                    ),
                )
                unique_rows_added = connection.total_changes - changes_before
                duplicate_count += len(chunk) - unique_rows_added
            connection.commit()
        finally:
            # Windows에서는 파일을 닫아야 임시 폴더를 정상적으로 지울 수 있습니다.
            connection.close()

    print(f"\n===== {file_path.name} =====")
    print(f"1. 행과 열의 개수: {row_count}행, {len(columns)}열")
    print("2. 전체 열 이름:")
    print(columns)
    print("3. 각 열의 데이터 유형:")
    for column in columns:
        dtypes = sorted(observed_dtypes[column])
        if not dtypes:
            dtype_description = "데이터 행 없음"
        elif len(dtypes) == 1:
            dtype_description = dtypes[0]
        else:
            dtype_description = "청크별로 다름 (" + ", ".join(dtypes) + ")"
        print(f"   - {column}: {dtype_description}")
    print("4. 처음 5개 행:")
    print(first_rows.to_string(index=False))
    print("5. 각 열의 결측치 개수:")
    for column, count in null_counts.items():
        print(f"   - {column}: {count}")
    print(f"6. 중복 행의 개수: {duplicate_count}")


def main():
    """data 폴더의 지정된 두 CSV 파일을 차례로 확인합니다."""
    for file_name in CSV_FILES:
        file_path = DATA_DIR / file_name
        if not file_path.is_file():
            raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다: {file_path}")
        inspect_csv(file_path)


if __name__ == "__main__":
    main()
