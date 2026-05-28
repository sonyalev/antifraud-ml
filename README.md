#  Покроковий запуск пайплайну проєкту

У файлі `main.py` можете керувати процесом виконання антифрод-системи. Нижче наведено повний суцільний код проєкту, який об'єднує розрахунок динамічних ознак, навчання моделі та запуск симуляції:

```python


GLOBAL_PATH = 'rules/global_rules.json'
CUSTOM_PATH = 'rules/custom_rules.json'

def main():
    # -------------------------------------------------------------------------
    # ЕТАП 1: Розрахунок та додавання динамічних ознак (Блок 1)
    # -------------------------------------------------------------------------
    df_stage1 = pd.read_csv('data/dat_150000.csv')
    df_stage1 = preprocess_data(df_stage1)
    df_stage1 = generate_card_ids(df_stage1)
    df_stage1 = add_velocity_features(df_stage1)
    df_stage1.to_csv('data/t_150000.csv', index=False)

    # -------------------------------------------------------------------------
    # ЕТАП 2: Навчання та збереження ML-моделі
    # -------------------------------------------------------------------------
    df_stage2 = pd.read_csv('data/t_200000_3.csv')
    model_trained, X_test, y_test = train_model(df_stage2)
    model_trained.save_model('models/v_200000_5.cbm')

    # -------------------------------------------------------------------------
    # ЕТАП 3: Симуляція транзакцій у реальному часі (Тестовий сценарій)
    # -------------------------------------------------------------------------
    print("Розрахунок динамічних ознак для симулятора...\n")
    df_sim = pd.read_csv('data/TC-03.csv')
    df_sim = preprocess_data(df_sim)
    df_sim = generate_card_ids(df_sim)
    df_sim = add_velocity_features(df_sim)
    df_sim.to_csv('data/t_tc.csv', index=False)

    # Завантаження моделі та запуск перевірки правил оркестратора
    model = CatBoostClassifier()
    model.load_model('models/v_01.cbm')
    
    simulator = AntiFraudSimulator(GLOBAL_PATH, CUSTOM_PATH)
    report = simulator.run_simulation(df_sim, model=model, features_list=FEATURES, delay=1)

    # Фіксація результатів та вивід фінального звіту
    print("\n====== ЗВІТ СИМУЛЯЦІЇ ======")
    print(report['decision'].value_counts())
    print("\nЗаблоковані ордери та причини:")
    print(report[report['decision'] == 'BLOCK'][['psp_order_id', 'reason']].head())

if __name__ == "__main__":
    main()