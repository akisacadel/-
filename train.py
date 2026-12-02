"""중고 도서 가격 회귀 모델을 비교·튜닝하고 최종 모델을 저장합니다."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed_books.csv"
MODEL_PATH = BASE_DIR / "model.joblib"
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
    """범주형 열을 원-핫 인코딩하고 전처리와 모델을 하나로 묶습니다."""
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
            ("model", clone(model)),
        ]
    )


def calculate_metrics(actual, predicted):
    """실제 가격과 예측 가격으로 회귀 성능 지표를 계산합니다."""
    mse = mean_squared_error(actual, predicted)
    return {
        "R²": r2_score(actual, predicted),
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mse,
        "RMSE": mse**0.5,
    }


def main():
    """데이터를 분할하고 모델을 튜닝·평가한 뒤 최종 파이프라인을 저장합니다."""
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

    overlap = set(train_data["ItemId"]) & set(test_data["ItemId"])
    if overlap:
        raise RuntimeError("학습 데이터와 최종 평가 데이터에 ItemId가 겹칩니다.")

    # 고정된 시드로 학습 부분에서만 최대 5만 행을 추출합니다.
    train_sample = train_data.sample(
        n=min(MAX_SAMPLE_SIZE, len(train_data)),
        random_state=RANDOM_STATE,
    )
    X_sample = train_sample[FEATURE_COLUMNS]
    y_sample = train_sample["Price"]
    groups_sample = train_sample["ItemId"]

    print(
        f"\nGroupShuffleSplit 결과: 학습 {len(train_data):,}행, "
        f"최종 평가용 {len(test_data):,}행"
    )
    print(f"양쪽에 중복 포함된 ItemId 수: {len(overlap)}")
    print(f"모델 비교·튜닝 표본: {len(train_sample):,}행")
    print(f"재현 설정: random_state={RANDOM_STATE}, test_size=0.2")

    # 같은 3겹 그룹 분할을 기본 모델 비교와 GridSearchCV에 재사용합니다.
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
    model_specs = {}
    for model_name, model, scale_numeric in models:
        model_specs[model_name] = (model, scale_numeric)
        print(f"\n===== {model_name} 교차검증 시작 =====", flush=True)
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
            fold_scores.append(
                calculate_metrics(y_sample.iloc[valid_indices], predictions)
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

    # 2 x 2 x 2 = 총 8개 조합만 평가해 실행 시간을 제한합니다.
    print("\n===== HistGradientBoosting 하이퍼파라미터 튜닝 시작 =====", flush=True)
    tuning_pipeline = make_model_pipeline(
        HistGradientBoostingRegressor(random_state=RANDOM_STATE)
    )
    parameter_grid = {
        "model__max_iter": [100, 150],
        "model__max_leaf_nodes": [15, 31],
        "model__learning_rate": [0.05, 0.1],
    }
    grid_search = GridSearchCV(
        estimator=tuning_pipeline,
        param_grid=parameter_grid,
        scoring={
            "r2": "r2",
            "mae": "neg_mean_absolute_error",
            "mse": "neg_mean_squared_error",
        },
        refit="r2",
        cv=group_kfold,
        n_jobs=1,
        verbose=2,
    )
    grid_search.fit(X_sample, y_sample, groups=groups_sample)

    best_index = grid_search.best_index_
    cv_results = grid_search.cv_results_
    tuned_mse = -cv_results["mean_test_mse"][best_index]
    tuned_metrics = {
        "모델": "HistGradientBoostingRegressor (튜닝)",
        "R²": cv_results["mean_test_r2"][best_index],
        "MAE": -cv_results["mean_test_mae"][best_index],
        "MSE": tuned_mse,
        "RMSE": tuned_mse**0.5,
    }
    results.append(tuned_metrics)
    model_specs[tuned_metrics["모델"]] = (
        HistGradientBoostingRegressor(
            random_state=RANDOM_STATE,
            **{
                key.split("__", 1)[1]: value
                for key, value in grid_search.best_params_.items()
            },
        ),
        False,
    )

    result_table = pd.DataFrame(results)
    print("\n===== 튜닝 전후 교차검증 성능 =====")
    before_tuning = result_table.loc[
        result_table["모델"] == "HistGradientBoostingRegressor"
    ].iloc[0]
    print(
        f"튜닝 전 HistGradientBoostingRegressor: "
        f"R²={before_tuning['R²']:.4f}, MAE={before_tuning['MAE']:.2f}, "
        f"MSE={before_tuning['MSE']:.2f}, RMSE={before_tuning['RMSE']:.2f}"
    )
    print(
        f"튜닝 후 HistGradientBoostingRegressor: "
        f"R²={tuned_metrics['R²']:.4f}, MAE={tuned_metrics['MAE']:.2f}, "
        f"MSE={tuned_metrics['MSE']:.2f}, RMSE={tuned_metrics['RMSE']:.2f}"
    )
    print(f"최적 하이퍼파라미터: {grid_search.best_params_}")

    print("\n===== 기존 네 모델과 튜닝 모델 비교 (3겹 교차검증 평균) =====")
    print(result_table.round(4).to_string(index=False))

    # R²를 먼저 고려하고, 최고 R²와 차이가 0.005 이내인 모델 중 MAE가 낮은 것을 택합니다.
    best_r2 = result_table["R²"].max()
    eligible_models = result_table.loc[result_table["R²"] >= best_r2 - 0.005]
    selected_row = eligible_models.loc[eligible_models["MAE"].idxmin()]
    selected_name = selected_row["모델"]
    selected_model, scale_numeric = model_specs[selected_name]
    print(
        f"\n최종 모델 선택: {selected_name} "
        f"(R²={selected_row['R²']:.4f}, MAE={selected_row['MAE']:.2f})"
    )
    print(
        "선정 기준: R² 최고점에서 0.005 이내인 모델 중 MAE가 가장 낮은 모델을 선택했습니다."
    )

    # 튜닝 표본이 아닌 전체 학습 분할로 선택된 파이프라인을 다시 학습합니다.
    print(f"\n전체 학습 데이터 {len(train_data):,}행으로 최종 모델 학습 중...", flush=True)
    final_model = make_model_pipeline(
        selected_model,
        scale_numeric=scale_numeric,
    )
    final_model.fit(train_data[FEATURE_COLUMNS], train_data["Price"])

    # 모델 선택과 튜닝이 끝난 뒤에만 최종 평가 데이터를 사용합니다.
    print(f"최종 평가 데이터 {len(test_data):,}행으로 평가 중...", flush=True)
    test_predictions = final_model.predict(test_data[FEATURE_COLUMNS])
    final_metrics = calculate_metrics(test_data["Price"], test_predictions)
    print("\n===== 최종 평가 데이터 성능 =====")
    for metric, score in final_metrics.items():
        print(f"{metric}: {score:.4f}")
    print(f"목표 R² 0.8 달성 여부: {'달성' if final_metrics['R²'] >= 0.8 else '미달'}")

    # 전처리와 모델이 포함된 파이프라인을 저장하고 다시 불러와 예측을 확인합니다.
    joblib.dump(final_model, MODEL_PATH, compress=3)
    loaded_model = joblib.load(MODEL_PATH)
    example_book = train_data[FEATURE_COLUMNS].iloc[[0]]
    example_prediction = loaded_model.predict(example_book)[0]
    print(f"\n모델 저장 및 불러오기 성공: {MODEL_PATH}")
    print(f"모델 파일 크기: {MODEL_PATH.stat().st_size:,} bytes")
    print(f"예측 입력 변수: {FEATURE_COLUMNS}")
    print(f"사용 가능한 도서 분야: {sorted(train_data['Category'].dropna().unique())}")
    print(f"사용 가능한 도서 상태: {sorted(train_data['Quality'].dropna().unique())}")
    print(f"예시 도서 예측 중고 가격: {example_prediction:,.0f}원")


if __name__ == "__main__":
    main()
