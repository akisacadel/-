"""저장된 모델을 이용해 중고 도서 가격을 예측하는 CLI 프로그램입니다."""

from pathlib import Path
import math

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
FEATURE_COLUMNS = [
    "RegularPrice",
    "YearsSincePublication",
    "SalesPoint",
    "Category",
    "Quality",
]


def load_model_and_options():
    """모델을 불러오고 실제 학습된 분야 목록을 파이프라인에서 읽습니다."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    if list(model.feature_names_in_) != FEATURE_COLUMNS:
        raise ValueError("모델의 입력 변수 구성이 예상한 형식과 다릅니다.")

    encoder = model.named_steps["preprocessor"].named_transformers_["categorical"]
    categories = [str(value) for value in encoder.categories_[0]]
    qualities = [str(value) for value in encoder.categories_[1]]
    return model, categories, qualities


def ask_positive_number(prompt):
    """0보다 큰 숫자가 입력될 때까지 반복해서 질문합니다."""
    while True:
        value = input(prompt).strip().replace(",", "")
        try:
            number = float(value)
        except ValueError:
            print("오류: 숫자로 입력해 주세요.")
            continue

        if not math.isfinite(number):
            print("오류: 유효한 숫자를 입력해 주세요.")
            continue
        if number <= 0:
            print("오류: 0보다 큰 값을 입력해 주세요.")
            continue
        return number


def ask_nonnegative_number(prompt):
    """0 이상의 숫자가 입력될 때까지 반복해서 질문합니다."""
    while True:
        value = input(prompt).strip().replace(",", "")
        try:
            number = float(value)
        except ValueError:
            print("오류: 숫자로 입력해 주세요.")
            continue

        if not math.isfinite(number):
            print("오류: 유효한 숫자를 입력해 주세요.")
            continue
        if number < 0:
            print("오류: 음수는 입력할 수 없습니다.")
            continue
        return number


def ask_category(categories):
    """모델이 학습한 도서 분야 중 번호로 선택하도록 합니다."""
    print("\n도서 분야를 선택하세요:")
    for number, category in enumerate(categories, start=1):
        print(f"  {number}. {category}")

    while True:
        answer = input("분야 번호: ").strip()
        try:
            selection = int(answer)
        except ValueError:
            print("오류: 목록에 있는 번호를 입력해 주세요.")
            continue

        if 1 <= selection <= len(categories):
            return categories[selection - 1]
        print(f"오류: 1부터 {len(categories)} 사이의 번호를 입력해 주세요.")


def ask_quality(qualities):
    """모델이 학습한 도서 상태 중 번호로 선택하도록 합니다."""
    print("\n도서 상태를 선택하세요:")
    for number, quality in enumerate(qualities, start=1):
        print(f"  {number}. {quality}")

    while True:
        answer = input("상태 번호: ").strip()
        try:
            selection = int(answer)
        except ValueError:
            print("오류: 1, 2, 3 중 하나를 입력해 주세요.")
            continue

        if 1 <= selection <= len(qualities):
            return qualities[selection - 1]
        print(f"오류: 1부터 {len(qualities)} 사이의 번호를 입력해 주세요.")


def collect_book_details(categories):
    """도서 정가, 출판 기간, 판매지수와 분야를 입력받습니다."""
    regular_price = ask_positive_number("도서 정가(원, 0보다 큰 값): ")
    years = ask_nonnegative_number("출판 후 경과 기간(년, 0 이상): ")
    sales_point = ask_nonnegative_number("판매지수(0 이상): ")
    category = ask_category(categories)

    return pd.DataFrame(
        [
            {
                "RegularPrice": regular_price,
                "YearsSincePublication": years,
                "SalesPoint": sales_point,
                "Category": category,
            }
        ]
    )


def collect_book_information(categories, qualities):
    """예측에 필요한 도서 정보에 상태를 추가해 DataFrame으로 만듭니다."""
    book = collect_book_details(categories)
    book["Quality"] = ask_quality(qualities)
    # 저장된 파이프라인이 요구하는 열 이름과 순서로 맞춥니다.
    return book[FEATURE_COLUMNS]


def predict_price(model, categories, qualities):
    """도서 정보를 입력받아 예상 중고 가격을 출력합니다."""
    book = collect_book_information(categories, qualities)
    predicted_price = round(float(model.predict(book)[0]))
    print(f"\n예측 중고 가격: {predicted_price:,}원")
    print("안내: 2024년 7월 수집 데이터를 기반으로 한 추정값이며 실제 거래 가격을 보장하지 않습니다.")


def evaluate_price(model, categories, qualities):
    """AI 예상가와 실제 매물 가격을 비교해 참고용 평가를 출력합니다."""
    book = collect_book_information(categories, qualities)
    predicted_price = round(float(model.predict(book)[0]))
    actual_price = ask_positive_number("실제 중고 매물 가격(원, 0보다 큰 값): ")
    difference = actual_price - predicted_price

    print("\n===== 구매 가격 적정성 평가 =====")
    print(f"AI 예측 중고 가격: {predicted_price:,}원")
    print(f"실제 중고 매물 가격: {actual_price:,.0f}원")
    print(f"가격 차이(실제 매물가 - AI 예측가): {difference:+,.0f}원")

    if predicted_price <= 0:
        print("차이 비율: 계산할 수 없음 (AI 예측 가격이 0원 이하입니다.)")
        print("가격 비교: 예측 가격이 0원 이하이므로 평가할 수 없습니다.")
    else:
        difference_rate = difference / predicted_price * 100
        print(f"AI 예측 가격 대비 차이 비율: {difference_rate:+.2f}%")

        if difference_rate < -10 and not math.isclose(
            difference_rate, -10, rel_tol=0, abs_tol=1e-9
        ):
            assessment = "예측 가격보다 저렴한 매물"
        elif difference_rate > 10 and not math.isclose(
            difference_rate, 10, rel_tol=0, abs_tol=1e-9
        ):
            assessment = "예측 가격보다 비싼 매물"
        else:
            assessment = "예측 가격과 유사한 매물"
        print(f"평가: {assessment}")

    print("안내: ±10%는 프로그램의 참고용 비교 기준이며, 실제 시장에서 검증된 적정 가격 기준은 아닙니다.")
    print("안내: AI 예측 가격은 2024년 7월 수집 데이터를 기반으로 한 추정값입니다.")


def compare_quality_prices(model, categories, qualities):
    """같은 도서 정보에서 최상·상·중 상태별 예상 가격을 비교합니다."""
    book_details = collect_book_details(categories)
    comparison_qualities = ["최상", "상", "중"]
    if any(quality not in qualities for quality in comparison_qualities):
        print("모델에서 최상, 상, 중 상태를 모두 찾지 못해 비교할 수 없습니다.")
        return

    # 같은 입력 정보에 상태만 바꿔 세 행을 만든 뒤 한 번에 예측합니다.
    books = pd.concat(
        [
            book_details.assign(Quality=quality)
            for quality in comparison_qualities
        ],
        ignore_index=True,
    )[FEATURE_COLUMNS]
    predicted_prices = [
        round(float(price)) for price in model.predict(books)
    ]
    prices = dict(zip(comparison_qualities, predicted_prices))

    print("\n===== 도서 상태별 예상 중고 가격 =====")
    for quality in comparison_qualities:
        print(f"  {quality}: {prices[quality]:,}원")

    print("\n상태별 예상 가격 차이:")
    print(f"  최상 - 상: {prices['최상'] - prices['상']:+,}원")
    print(f"  상 - 중: {prices['상'] - prices['중']:+,}원")
    print(f"  최상 - 중: {prices['최상'] - prices['중']:+,}원")
    print("안내: 예측 가격은 2024년 7월 수집 데이터를 기반으로 한 추정값이며 실제 거래 가격을 보장하지 않습니다.")


def main():
    """모델을 한 번 불러오고 사용자가 종료할 때까지 메뉴를 제공합니다."""
    try:
        model, categories, qualities = load_model_and_options()
    except (OSError, ValueError, KeyError, AttributeError) as error:
        print(f"모델을 불러오지 못했습니다: {error}")
        return

    print("중고 도서 구매 및 판매 지원 프로그램")
    print("안내: 예측 가격은 2024년 7월 수집 데이터를 기반으로 한 추정값입니다.")

    while True:
        print("\n메뉴")
        print("1. 중고 도서 가격 예측")
        print("2. 구매 가격 적정성 평가")
        print("3. 도서 상태별 예상 가격 비교")
        print("0. 프로그램 종료")
        choice = input("메뉴 번호를 입력하세요: ").strip()

        if choice == "1":
            predict_price(model, categories, qualities)
        elif choice == "2":
            evaluate_price(model, categories, qualities)
        elif choice == "3":
            compare_quality_prices(model, categories, qualities)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("오류: 1, 2, 3 또는 0을 입력해 주세요.")


if __name__ == "__main__":
    main()
