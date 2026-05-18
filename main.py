import pandas as pd
from catboost import CatBoostClassifier
from src.config import FEATURES
from src.data_filling import generate_card_ids

from src.preprocessing import preprocess_data
from src.simulator import AntiFraudSimulator
from src.velocity_check import add_velocity_features
from src.train_model import train_model

GLOBAL_PATH = 'rules/global_rules.json'
CUSTOM_PATH = 'rules/custom_rules.json'

# def main():
#
#     # df = pd.read_csv('data/dat_200.csv')
#     # df = preprocess_data(df)
#     # df = generate_card_ids(df)
#     # df = add_velocity_features(df)
#     # df.to_csv('data/t_200000_3.csv', index=False)
#
#     # df = pd.read_csv('data/t_200000_3.csv')
#     #
#     #
#     # model, X_test, y_test = train_model(df)
#     # model.save_model('models/v_200000_3.cbm')
#
#
#
#
#
#     model = CatBoostClassifier()
#     model.load_model('models/v_200.cbm')
#
#
#
#     df = pd.read_csv('data/dat_20.csv')
#     df = preprocess_data(df)
#     df = generate_card_ids(df)
#     df = add_velocity_features(df)
#     model = CatBoostClassifier()
#     model.load_model('models/v_200.cbm')
#
#
#
#     simulator = AntiFraudSimulator(GLOBAL_PATH, CUSTOM_PATH)
#     report = simulator.run_simulation(df, model=model, features_list=FEATURES)
#
#     print(report['decision'].value_counts())
#     print(report[report['decision'] == 'BLOCK'][['reason']].head())





    # model = CatBoostClassifier()
    # model.load_model('models/v_200000_2.cbm')
    # df = pd.read_csv('data/t_200000_2.csv')
    #
    # fi_results = analyze_feature_importance(model, model.feature_names_)
    #
    # zero_importance = fi_results[fi_results['importance'] == 0]
    # if not zero_importance.empty:
    #     print(f"\n {len(zero_importance)} ознак з нульовою важливістю. Їх можна видалити.")
    #     print(zero_importance['feature'].tolist())


def main():
    print("====== ЗАПУСК СИСТЕМНОГО МОНІТОРИНГУ ТА ІМІТАЦІЇ ======\n")

    df = pd.read_csv('data/dat_20.csv')
    df = preprocess_data(df)
    df = generate_card_ids(df)
    df = add_velocity_features(df)

    model = CatBoostClassifier()
    model.load_model('models/v_200000_3.cbm')
    simulator = AntiFraudSimulator(GLOBAL_PATH, CUSTOM_PATH)
    report = simulator.run_simulation(df, model=model, features_list=FEATURES, delay=1)

    print("\n====== ФІНАЛЬНИЙ МЕТРИЧНИЙ ЗВІТ СИМУЛЯЦІЇ ======")
    print(report['decision'].value_counts())
    print("\nПерші заблоковані замовлення та причини:")
    print(report[report['decision'] == 'BLOCK'][['psp_order_id', 'reason']].head())


if __name__ == "__main__":
    main()