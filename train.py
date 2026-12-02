"""중고 도서 가격 예측을 위한 기본 회귀 모델을 비교합니다."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed_books.csv"
RANDOM_STATE = 42
MAX_SAMPLE_SIZE = 50_000
TARGET_QUALITIES = ["최상", "상", "중"]

FEATURE_COLUMNS = [
    "RegularPrice",
    "YearsSincePublication",
    "SalesPoint",
    "Category",
    "Quality",
]
NUMERIC_COLUMNS = ["RegularPrice", "YearsSincePublication", "SalesPoint"]
CATEGORICAL_COLUMNS = ["Category", "Quality"]


def make_model_pipeline(model, scale_numeric=False):
    """범주형 열을 원-핫 인코딩하고 모델과 함께 전처리를 학습합니다."""
    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_COLUMNS),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def main():
    """도서 상태를 필터링하고 그룹 분할 및 교차검증으로 모델을 비교합니다."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"전처리 데이터 파일을 찾을 수 없습니다: {DATA_PATH}")

    data = pd.read_csv(
        DATA_PATH,
        encoding="utf-8-sig",
        dtype={"ItemId": "string", "Category": "string", "Quality": "string"},
    )
    original_rows = len(data)

    # 상태 값이 최상, 상, 중인 행만 사용하고 나머지 행 수를 보고합니다.
    excluded_counts = data.loc[
        ~data["Quality"].isin(TARGET_QUALITIES), "Quality"
    ].value_counts(dropna=False)
    data = data.loc[data["Quality"].isin(TARGET_QUALITIES)].copy()

    print(f"전체 데이터 행 수: {original_rows:,}")
    print(f"학습 대상 상태(최상·상·중) 행 수: {len(data):,}")
    print(f"제외한 행 수: {original_rows - len(data):,}")
    print("제외된 상태별 행 수:")
    if excluded_counts.empty:
        print("  없음")
    else:
        for quality, count in excluded_counts.items():
            print(f"  {quality}: {count:,}")
    print("제외 이유: '균일가'는 도서 상태가 아니며, '하'는 표본 수가 매우 적어 제외합니다.")

    # ItemId는 분할 그룹으로만 쓰며 예측 입력 X에는 넣지 않습니다.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )
    train_indices, test_indices = next(
        splitter.split(data, groups=data["ItemId"])
    )
    train_data = data.iloc[train_indices].copy()
    test_data = data.iloc[test_indices].copy()

    # 고정된 시드로 학습 부분에서만 최대 5만 행을 추출합니다.
    train_sample = train_data.sample(
        n=min(MAX_SAMPLE_SIZE, len(train_data)),
        random_state=RANDOM_STATE,
    )
    X_sample = train_sample[FEATURE_COLUMNS]
    y_sample = train_sample["Price"]
    groups_sample = train_sample["ItemId"]

    overlap = set(train_data["ItemId"]) & set(test_data["ItemId"])
    print(
        f"\nGroupShuffleSplit 결과: 학습 {len(train_data):,}행, "
        f"최종 평가용 {len(test_data):,}행"
    )
    print(f"양쪽에 중복 포함된 ItemId 수: {len(overlap)}")
    print(f"모델 비교 표본: {len(train_sample):,}행 (학습 데이터에서만 추출)")
    print(f"재현 설정: random_state={RANDOM_STATE}, test_size=0.2")

    # 동일한 5만 행과 동일한 그룹 분할을 모든 모델에 사용합니다.
    group_kfold = GroupKFold(n_splits=3)
    folds = list(group_kfold.split(X_sample, y_sample, groups_sample))

    models = [
        ("LinearRegression", LinearRegression(), True),
        ("DecisionTreeRegressor", DecisionTreeRegressor(random_state=RANDOM_STATE), False),
        ("RandomForestRegressor", RandomForestRegressor(random_state=RANDOM_STATE), False),
        (
            "HistGradientBoostingRegressor",
            HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            False,
        ),
    ]

    results = []
    for model_name, model, scale_numeric in models:
        print(f"\n===== {model_name} 학습 시작 =====", flush=True)
        fold_scores = []

        for fold_number, (fit_indices, valid_indices) in enumerate(folds, start=1):
            print(
                f"{model_name}: 교차검증 {fold_number}/3 학습 중 "
                f"(학습 {len(fit_indices):,}행, 검증 {len(valid_indices):,}행)",
                flush=True,
            )
            pipeline = make_model_pipeline(model, scale_numeric=scale_numeric)
            pipeline.fit(X_sample.iloc[fit_indices], y_sample.iloc[fit_indices])
            predictions = pipeline.predict(X_sample.iloc[valid_indices])
            actual = y_sample.iloc[valid_indices]

            mse = mean_squared_error(actual, predictions)
            fold_scores.append(
                {
                    "R²": r2_score(actual, predictions),
                    "MAE": mean_absolute_error(actual, predictions),
                    "MSE": mse,
                    "RMSE": mse**0.5,
                }
            )
            print(f"{model_name}: 교차검증 {fold_number}/3 완료", flush=True)

        # 세 검증 폴드 점수의 평균을 모델 비교표에 기록합니다.
        results.append(
            {
                "모델": model_name,
                **{
                    metric: sum(score[metric] for score in fold_scores)
                    / len(fold_scores)
                    for metric in ("R²", "MAE", "MSE", "RMSE")
                },
            }
        )

    result_table = pd.DataFrame(results)
    print("\n===== 3겹 교차검증 모델 비교 (폴드 평균) =====")
    print(result_table.round(4).to_string(index=False))
    best_r2 = result_table.loc[result_table["R²"].idxmax(), "모델"]
    best_mae = result_table.loc[result_table["MAE"].idxmin(), "모델"]
    print("\n모델별 특징과 성능 비교:")
    print(f"  R²가 가장 높은 모델: {best_r2}")
    print(f"  평균 절대 오차(MAE)가 가장 낮은 모델: {best_mae}")
    print("  LinearRegression: 선형 관계의 기준 모델이며 수치형 변수 표준화를 적용합니다.")
    print("  DecisionTreeRegressor: 비선형 관계를 표현하지만 단일 나무라 과적합할 수 있습니다.")
    print("  RandomForestRegressor: 여러 나무의 예측을 평균해 안정성을 높이는 대신 학습이 무겁습니다.")
    print("  HistGradientBoostingRegressor: 이전 오차를 보완하는 방식으로 학습하며 큰 데이터에 효율적입니다.")
    print("  네 모델 모두 Category와 Quality에 원-핫 인코딩을 적용했습니다.")
    print(
        "\n최종 평가 데이터는 성능 계산이나 모델 선택에 사용하지 않았습니다. "
        "같은 CSV 행 순서와 필터, random_state=42로 다시 실행하면 "
        "동일한 그룹 분할과 학습 표본을 재현할 수 있습니다."
    )


if __name__ == "__main__":
    main()
