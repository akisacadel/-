"""중고 도서 가격 예측을 위해 두 CSV 파일을 정리하고 결합합니다."""

from collections import Counter
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_PATH = DATA_DIR / "processed_books.csv"
COLLECTION_DATE = pd.Timestamp("2024-07-18")
CHUNK_SIZE = 50_000

BOOK_COLUMNS = [
    "ItemId",
    "RegularPrice",
    "PublishDate",
    "SalesPoint",
    "Category",
    "BestsellerWeek",
]
USED_COLUMNS = ["ItemId", "Price", "Quality"]
OUTPUT_COLUMNS = [
    "ItemId",
    "RegularPrice",
    "YearsSincePublication",
    "SalesPoint",
    "Category",
    "Quality",
    "Price",
]
NUMERIC_COLUMNS = [
    "RegularPrice",
    "YearsSincePublication",
    "SalesPoint",
    "Price",
]


def parse_number(values):
    """숫자 문자열에서 천 단위 쉼표를 제거한 뒤 숫자로 변환합니다."""
    cleaned = values.str.strip().str.replace(",", "", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


def parse_snapshot_date(values):
    """'2024년7월18일'과 같은 주간 기록 날짜를 날짜형으로 변환합니다."""
    parts = values.str.extract(r"(\d{4})\D+(\d{1,2})\D+(\d{1,2})")
    date_text = (
        parts[0]
        + "-"
        + parts[1].str.zfill(2)
        + "-"
        + parts[2].str.zfill(2)
    )
    return pd.to_datetime(date_text, format="%Y-%m-%d", errors="coerce")


def load_book_features():
    """주간 도서 기록을 정리해 ItemId마다 최신 유효 기록 한 행을 만듭니다."""
    book_parts = []
    raw_missing = Counter()
    source_rows = 0
    invalid_snapshot_rows = 0

    for chunk in pd.read_csv(
        DATA_DIR / "bestseller_240718.csv",
        encoding="utf-8-sig",
        usecols=BOOK_COLUMNS,
        dtype="string",
        chunksize=CHUNK_SIZE,
    ):
        source_rows += len(chunk)
        for column in BOOK_COLUMNS:
            raw_missing[column] += int(chunk[column].isna().sum())

        item_id = chunk["ItemId"].str.strip().replace("", pd.NA)
        regular_price = parse_number(chunk["RegularPrice"])
        sales_point = parse_number(chunk["SalesPoint"])
        publish_date = pd.to_datetime(
            chunk["PublishDate"], format="%Y%m%d", errors="coerce"
        )
        snapshot_date = parse_snapshot_date(chunk["BestsellerWeek"])

        # 정가와 판매지수는 음수일 수 없고, 정가 0은 사용할 수 없는 값으로 봅니다.
        valid_rows = (
            item_id.notna()
            & regular_price.notna()
            & (regular_price > 0)
            & sales_point.notna()
            & (sales_point >= 0)
            & publish_date.notna()
            & (publish_date <= COLLECTION_DATE)
            & snapshot_date.notna()
            & (snapshot_date <= COLLECTION_DATE)
        )
        invalid_snapshot_rows += int((~valid_rows).sum())

        if not valid_rows.any():
            continue

        valid_books = pd.DataFrame(
            {
                "ItemId": item_id[valid_rows],
                "RegularPrice": regular_price[valid_rows],
                "YearsSincePublication": (
                    (COLLECTION_DATE - publish_date[valid_rows]).dt.days / 365.25
                ),
                "SalesPoint": sales_point[valid_rows],
                "Category": chunk.loc[valid_rows, "Category"]
                .str.strip()
                .replace("", pd.NA)
                .fillna("미분류"),
                "_SnapshotDate": snapshot_date[valid_rows],
            }
        )

        # 각 청크에서 책마다 가장 최근 유효 주간 기록만 남깁니다.
        valid_books = valid_books.sort_values(
            "_SnapshotDate", kind="stable"
        ).drop_duplicates("ItemId", keep="last")
        book_parts.append(valid_books)

    if not book_parts:
        raise ValueError("유효한 도서 기본 정보가 없어 전처리를 진행할 수 없습니다.")

    books = pd.concat(book_parts, ignore_index=True)
    books = books.sort_values(
        ["ItemId", "_SnapshotDate"], kind="stable"
    ).drop_duplicates("ItemId", keep="last")
    books = books.drop(columns="_SnapshotDate").reset_index(drop=True)

    return books, source_rows, invalid_snapshot_rows, raw_missing


def merge_used_products(book_features):
    """중고 상품을 청크 단위로 읽어 도서 정보와 many-to-one 결합합니다."""
    source_rows = 0
    invalid_used_rows = 0
    unmatched_rows = 0
    joined_rows = 0
    raw_missing = Counter()
    output_started = False

    for chunk in pd.read_csv(
        DATA_DIR / "usedproduct_240718.csv",
        encoding="utf-8-sig",
        usecols=USED_COLUMNS,
        dtype="string",
        chunksize=CHUNK_SIZE,
    ):
        source_rows += len(chunk)
        for column in USED_COLUMNS:
            raw_missing[column] += int(chunk[column].isna().sum())

        item_id = chunk["ItemId"].str.strip().replace("", pd.NA)
        price = parse_number(chunk["Price"])
        valid_rows = item_id.notna() & price.notna() & (price > 0)
        invalid_used_rows += int((~valid_rows).sum())

        if not valid_rows.any():
            continue

        used = pd.DataFrame(
            {
                "ItemId": item_id[valid_rows],
                "Price": price[valid_rows],
                "Quality": chunk.loc[valid_rows, "Quality"]
                .str.strip()
                .replace("", pd.NA)
                .fillna("상태 미상"),
            }
        )
        merged = used.merge(
            book_features,
            on="ItemId",
            how="left",
            validate="many_to_one",
            indicator=True,
        )
        joined_rows += len(merged)
        unmatched_rows += int((merged["_merge"] == "left_only").sum())

        # 출판 기간 등 도서 기본 정보가 없는 상품은 최종 데이터에서 제외합니다.
        merged = merged.loc[merged["_merge"] == "both", OUTPUT_COLUMNS]
        if merged.empty:
            continue

        merged.to_csv(
            OUTPUT_PATH,
            mode="a" if output_started else "w",
            header=not output_started,
            index=False,
            encoding="utf-8" if output_started else "utf-8-sig",
        )
        output_started = True

    if not output_started:
        pd.DataFrame(columns=OUTPUT_COLUMNS).to_csv(
            OUTPUT_PATH, index=False, encoding="utf-8-sig"
        )

    return (
        source_rows,
        invalid_used_rows,
        joined_rows,
        unmatched_rows,
        raw_missing,
    )


def print_results(book_info, book_stats, used_stats):
    """저장된 결과의 결측치, 상태 분포, 수치형 기초 통계량을 출력합니다."""
    (
        book_source_rows,
        invalid_snapshot_rows,
        book_missing,
    ) = book_stats
    (
        used_source_rows,
        invalid_used_rows,
        joined_rows,
        unmatched_rows,
        used_missing,
    ) = used_stats

    print("\n===== 전처리 결과 =====")
    print(f"베스트셀러 원본 행 수: {book_source_rows:,}")
    print(f"유효한 도서 기본 정보 수(ItemId당 1행): {len(book_info):,}")
    print(f"제외한 베스트셀러 주간 기록 수: {invalid_snapshot_rows:,}")
    print(f"베스트셀러 원본 결측치: {dict(book_missing)}")
    print(f"중고 상품 원본 행 수: {used_source_rows:,}")
    print(f"중고 상품 원본 결측치: {dict(used_missing)}")
    print(
        "유효한 중고 상품 결합 전 행 수: "
        f"{used_source_rows - invalid_used_rows:,}"
    )
    print(f"결합 후(제거 전) 행 수: {joined_rows:,}")
    print(f"유효하지 않은 중고 상품 행 수: {invalid_used_rows:,}")
    print(f"도서 기본 정보와 연결되지 않아 제외한 행 수: {unmatched_rows:,}")
    print(f"최종 저장 행 수: {joined_rows - unmatched_rows:,}")
    print(
        "전체 제거 행 수(중고 상품 기준): "
        f"{invalid_used_rows + unmatched_rows:,}"
    )

    missing_counts = Counter()
    quality_counts = Counter()
    for chunk in pd.read_csv(
        OUTPUT_PATH,
        encoding="utf-8-sig",
        usecols=OUTPUT_COLUMNS,
        dtype={"ItemId": "string", "Category": "string", "Quality": "string"},
        chunksize=CHUNK_SIZE,
    ):
        for column in OUTPUT_COLUMNS:
            missing_counts[column] += int(chunk[column].isna().sum())
        quality_counts.update(chunk["Quality"].value_counts(dropna=False).to_dict())

    print("\n최종 데이터 열별 결측치:")
    for column in OUTPUT_COLUMNS:
        print(f"  {column}: {missing_counts[column]:,}")

    print("\n도서 상태 종류와 빈도:")
    for quality, count in sorted(quality_counts.items()):
        print(f"  {quality}: {count:,}")

    numeric_data = pd.read_csv(
        OUTPUT_PATH,
        encoding="utf-8-sig",
        usecols=NUMERIC_COLUMNS,
    )
    print("\n주요 수치형 변수 기초 통계량:")
    print(numeric_data.describe().round(2).to_string())
    print(f"\n저장 위치: {OUTPUT_PATH}")


def main():
    """도서 정보를 정리하고 중고 상품 가격 데이터와 결합합니다."""
    book_features, book_source_rows, invalid_snapshot_rows, book_missing = (
        load_book_features()
    )
    used_stats = merge_used_products(book_features)
    book_stats = (book_source_rows, invalid_snapshot_rows, book_missing)
    print_results(book_features, book_stats, used_stats)


if __name__ == "__main__":
    main()
