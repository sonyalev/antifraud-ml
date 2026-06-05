import pandas as pd
from catboost import CatBoostClassifier

from src.analysis import analyze_feature_importance
from src.config import FEATURES, CAT_FEATURES, TARGET
from src.data_filling import generate_card_ids
from src.hyperparameters import run_hyperparameter_tuning

from src.preprocessing import preprocess_data
from src.simulator import AntiFraudSimulator
from src.velocity_check import add_velocity_features
from src.train_model import train_model

GLOBAL_PATH = 'rules/global_rules.json'
CUSTOM_PATH = 'rules/custom_rules.json'
#
# def main():
#
#     # 1 зчитуємо датасет та запускаємо додавання динамічних ознак
#     df = pd.read_csv('data/dat_150000.csv')
#     df = preprocess_data(df)
#     df = generate_card_ids(df)
#     df = add_velocity_features(df)
#     df.to_csv('data/t_150000.csv', index=False)
#
#     # 2 підбір гіперпаратемтів
#     df = pd.read_csv('data/t_150000.csv')
#     best_hyperparams = run_hyperparameter_tuning(
#         df=df,
#         features=FEATURES,
#         cat_features=CAT_FEATURES,
#         target_column=TARGET
#     )
#     print("[КРОК 3] Фіксація результатів для звіту")
#     print("=" * 60)
#     print("Процес оптимізації завершено!")
#     print(f"Знайдені оптимальні налаштування: {best_hyperparams}")
#     print("=" * 60)
#     print("\n[ІНФО] Етап підбору параметрів завершено. Модель готово до фінального тренування.")
#
#     # 3 навчання та збереження моделі
#     df = pd.read_csv('data/t_200000_3.csv')
#     model, X_test, y_test = train_model(df)
#     model.save_model('models/v_200000_5.cbm')
#
#     # 4 симулятор
#     model = CatBoostClassifier()
#     model.load_model('models/v_01.cbm')
#     simulator = AntiFraudSimulator(GLOBAL_PATH, CUSTOM_PATH)
#     report = simulator.run_simulation(df, model=model, features_list=FEATURES, delay=1)
#
#     print("\n====== ЗВІТ ======")
#     print(report['decision'].value_counts())
#     print("\nЗаблоковані ордери та причини:")
#     print(report[report['decision'] == 'BLOCK'][['psp_order_id', 'reason']].head())



def main():
    print("Розрахунок динамічних ознак\n")

    df = pd.read_csv('data/TC-03.csv')
    df = preprocess_data(df)
    df = generate_card_ids(df)
    df = add_velocity_features(df)
    df.to_csv('data/t_tc.csv', index=False)

    model = CatBoostClassifier()
    model.load_model('models/v_01.cbm')
    simulator = AntiFraudSimulator(GLOBAL_PATH, CUSTOM_PATH)
    report = simulator.run_simulation(df, model=model, features_list=FEATURES, delay=1)

    print("\n====== ЗВІТ ======")
    print(report['decision'].value_counts())
    print("\nЗаблоковані ордери та причини:")
    print(report[report['decision'] == 'BLOCK'][['psp_order_id', 'reason']].head())


# def main():
#     model = CatBoostClassifier()
#     model.load_model('models/v_01.cbm')
#
#     print("\n[АНАЛІТИКА] Розрахунок важливості ознак (Feature Importance)...")
#     fi_df = analyze_feature_importance(
#         model=model,
#         feature_names=FEATURES,
#         output_path="reports/"
#     )
#     fi_df.to_csv("reports/feature_importances_report.csv", index=False)
#     print("[ІНФО] Аналіз фіч завершено. ТОП-10 виведено вище, графік збережено в 'reports/'")
#


if __name__ == "__main__":
    main()