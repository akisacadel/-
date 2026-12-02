"""전처리된 중고 도서 데이터의 주요 분포와 관계를 시각화합니다."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed_books.csv"
GRAPH_DIR = BASE_DIR / "graphs"
RANDOM_STATE = 42
SCATTER_SAMPLE_SIZE = 10_000

NUMERIC_COLUMNS = [
    "RegularPrice",
    "YearsSincePublication",
    "SalesPoint",
    "Price",
]
REQUIRED_COLUMNS = NUMERIC_COLUMNS + ["Quality"]


def set_korean_font():
    """Windows에 설치된 맑은 고딕 글꼴을 그래프에 설정합니다."""
    font_path = Path("C:/Windows/Fonts/malgun.ttf")
    if font_path.is_file():
        font_manager.fontManager.addfont(str(font_path))
        font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
    else:
        # 다른 Windows 컴퓨터에서 맑은 고딕 경로가 다를 때 사용할 글꼴 후보입니다.
        font_name = "Malgun Gothic"

    plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False


def main():
    """전체 데이터 통계와 네 가지 그래프를 계산하고 저장합니다."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"전처리 데이터 파일을 찾을 수 없습니다: {DATA_PATH}")
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    # 분석에 필요한 열만 읽어 메모리 사용량을 줄입니다.
    data = pd.read_csv(
        DATA_PATH,
        encoding="utf-8-sig",
        usecols=REQUIRED_COLUMNS,
    )
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    missing_counts = data[REQUIRED_COLUMNS].isna().sum()
    if missing_counts.any():
        print("분석에 필요한 열의 결측치 개수:")
        print(missing_counts[missing_counts > 0].to_string())
        data = data.dropna(subset=REQUIRED_COLUMNS)
        print(f"결측치 행 제거 후 분석 행 수: {len(data):,}")

    sns.set_theme(style="whitegrid")
    set_korean_font()

    # 히스토그램은 전체 중고 가격을 사용합니다.
    plt.figure(figsize=(9, 6))
    sns.histplot(data=data, x="Price", bins=50, color="steelblue")
    plt.title("중고 도서 가격 분포")
    plt.xlabel("중고 판매 가격")
    plt.ylabel("도서 수")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "price_distribution.png", dpi=150)
    plt.close()

    # 산점도만 고정된 무작위 표본을 사용해 실행 시간을 줄입니다.
    scatter_data = data.sample(
        n=min(SCATTER_SAMPLE_SIZE, len(data)),
        random_state=RANDOM_STATE,
    )
    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=scatter_data,
        x="RegularPrice",
        y="Price",
        alpha=0.45,
        s=24,
    )
    plt.title(f"도서 정가와 중고 가격 관계 (표본 {len(scatter_data):,}권)")
    plt.xlabel("도서 정가")
    plt.ylabel("중고 판매 가격")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "regular_price_vs_used_price.png", dpi=150)
    plt.close()

    # 이상치는 통계 계산에 포함하고, 상자그림에서는 점만 숨겨 비교를 쉽게 합니다.
    plt.figure(figsize=(9, 6))
    sns.boxplot(data=data, x="Quality", y="Price", showfliers=False)
    plt.title("도서 상태별 중고 가격 분포")
    plt.xlabel("도서 상태")
    plt.ylabel("중고 판매 가격")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "price_by_quality.png", dpi=150)
    plt.close()

    # 상관계수와 히트맵은 결측치가 없는 전체 데이터를 사용합니다.
    correlation = data[NUMERIC_COLUMNS].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
    )
    plt.title("주요 수치형 변수 상관관계")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "numeric_correlation_heatmap.png", dpi=150)
    plt.close()

    print(f"분석 데이터 행 수: {len(data):,}")
    print("\n전체 데이터 상관계수:")
    print(correlation.round(3).to_string())
    print("\n중고 가격과 각 변수의 상관계수:")
    print(correlation["Price"].drop("Price").round(3).to_string())

    quality_summary = data.groupby("Quality", observed=True)["Price"].agg(
        ["count", "mean", "median"]
    )
    quality_summary = quality_summary.rename(
        columns={"count": "도서 수", "mean": "평균 가격", "median": "중앙값"}
    )
    print("\n도서 상태별 중고 가격 요약:")
    print(quality_summary.round(2).to_string())

    print(f"\n그래프 저장 폴더: {GRAPH_DIR}")
    for graph_path in sorted(GRAPH_DIR.glob("*.png")):
        print(f"  {graph_path.name}")


if __name__ == "__main__":
    main()
