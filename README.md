# 중고 도서 구매 및 판매 지원 프로그램

## 프로젝트 소개

중고 도서 구매자와 판매자가 책의 기본 정보를 바탕으로 예상 중고 가격을 확인하고, 매물 가격과 도서 상태별 가격을 비교할 수 있도록 만든 Python CLI 프로젝트입니다.

## 주요 기능

프로그램을 실행하면 메뉴에서 기능을 선택합니다.

1. **중고 도서 가격 예측**: 정가, 출판 후 경과 기간, 판매지수, 도서 분야와 상태를 입력하면 예상 중고 가격을 표시합니다.
2. **구매 가격 적정성 평가**: 도서 정보와 실제 매물 가격을 입력하면 AI 예상 가격, 가격 차이와 비율을 보여 줍니다. ±10% 이내를 유사 매물로 표시하지만, 이 비율은 프로젝트에서 설정한 참고 기준입니다.
3. **도서 상태별 예상 가격 비교**: 같은 도서 정보에 최상·상·중 상태를 각각 적용해 세 예상 가격과 차이를 비교합니다.
0. **프로그램 종료**

모든 예측은 2024년 7월 수집 데이터를 기반으로 한 추정값이며 실제 거래 가격을 보장하지 않습니다.

## 모델 개발 및 성능

`train.py`에서 다음 회귀 알고리즘을 비교했습니다.

- LinearRegression
- DecisionTreeRegressor
- RandomForestRegressor
- HistGradientBoostingRegressor

모델 비교와 하이퍼파라미터 탐색은 학습 데이터에서 추출한 최대 50,000행 및 3겹 GroupKFold 교차검증으로 수행했습니다. 최종 평가는 학습 및 튜닝에 사용하지 않은 그룹 분리 평가 데이터로 진행했습니다. R²를 우선 고려하고 최고 R²에 가까운 모델 중 MAE가 낮은 모델을 선택하여 HistGradientBoostingRegressor 파이프라인을 저장했습니다.

최종 평가 성능:

| 지표 | 결과 |
|---|---:|
| R² | 0.8977 |
| MAE | 562.07원 |
| MSE | 1,400,686.11원² |
| RMSE | 1,183.51원 |

**교차검증 성능 비교 주의사항:** 기본 모델의 RMSE는 각 폴드 RMSE의 평균으로 집계했으나, GridSearchCV 튜닝 모델의 RMSE는 평균 MSE의 제곱근으로 계산했습니다. 따라서 교차검증 표에서 기본 모델과 튜닝 모델의 RMSE는 집계 방식이 완전히 같지 않습니다. 최종 평가 데이터의 RMSE는 별도의 최종 예측값으로 계산했습니다.

## 파일 안내

| 파일/폴더 | 역할 |
|---|---|
| `inspect_data.py` | 원본 CSV의 구조, 결측치, 중복 행을 확인합니다. |
| `preprocess_data.py` | 원본 데이터를 정리하고 결합해 `data/processed_books.csv`를 생성합니다. |
| `visualize_data.py` | 탐색적 분석 결과를 `graphs/`에 PNG 그래프로 저장합니다. |
| `train.py` | 회귀 모델 비교·튜닝·평가를 수행하고 `model.joblib`을 생성합니다. |
| `app.py` | 저장된 모델을 불러와 세 가지 CLI 기능을 제공합니다. |
| `model.joblib` | 전처리기와 최종 학습 모델이 포함된 파이프라인입니다. |
| `data/` | 재현 작업에 필요한 원본 및 전처리 CSV를 두는 로컬 폴더입니다. |
| `graphs/` | 탐색적 분석 그래프를 저장합니다. |

## 설치 및 실행

이 프로젝트는 Python **3.14.5** 환경에서 확인했습니다. 가상 환경 사용을 권장합니다.

```bash
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

필요한 라이브러리를 설치합니다.

```bash
python -m pip install -r requirements.txt
```

프로젝트 폴더에서 CLI 프로그램을 실행합니다.

```bash
python app.py
```

일반적인 CLI 실행에는 `model.joblib`과 Python 라이브러리만 필요합니다. 원본 CSV를 내려받거나 `train.py`로 모델을 다시 학습할 필요가 없습니다. 다만 `joblib` 모델 파일은 scikit-learn 버전에 영향을 받을 수 있으므로 `requirements.txt`의 버전을 사용하는 것을 권장합니다.

## 데이터 및 재현 방법

사용한 데이터 저장소:

- [Aladin Book Dataset](https://github.com/kdt-3-second-Project/aladin_book_dataset)
- 원본 저장소의 [LICENSE](https://github.com/kdt-3-second-Project/aladin_book_dataset/blob/main/LICENSE)

원본 저장소에서 안내된 파일 위치:

- `dataset/bookinfo/bestseller_240718.csv`
- `dataset/usedinfo/usedproduct_240718.csv`

전처리와 모델 학습을 재현하려면 원본 저장소에서 위 CSV 파일을 내려받아 이 프로젝트의 `data/` 폴더에 다음 이름으로 둡니다.

- `data/bestseller_240718.csv`
- `data/usedproduct_240718.csv`

그다음 프로젝트 폴더에서 순서대로 실행합니다.

```bash
python inspect_data.py
python preprocess_data.py
python visualize_data.py
python train.py
```

`train.py`를 실행하면 기존 `model.joblib`이 새로 학습한 모델로 덮어써질 수 있습니다. 일반 사용자 CLI 실행만 원한다면 이 단계를 수행하지 마세요.

원본 저장소에는 MIT License가 명시되어 있지만, 이것만으로 수집된 데이터 자체의 모든 권리나 제3자 권리가 보장된다고 단정할 수는 없습니다. 데이터를 재사용하거나 배포할 때는 원본 저장소의 안내와 데이터에 적용되는 권리를 별도로 확인해 주세요.

## 한계

- 데이터와 모델은 2024년 7월 수집 시점의 정보에 기반하므로 현재 시장 가격과 다를 수 있습니다.
- 모델 예측은 참고용 추정치이며 실제 거래 가격이나 책의 상태를 보장하지 않습니다.
- 구매 가격 평가의 ±10% 구간은 프로그램에서 정한 참고 기준으로, 실제 시장에서 검증된 적정 가격 기준이 아닙니다.
- 모델 학습에서는 도서 상태 중 최상·상·중을 사용했습니다. 균일가와 하 상태의 매물은 학습 대상에서 제외했습니다.
