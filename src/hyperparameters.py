from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split


def run_hyperparameter_tuning(df, features, cat_features, target_column):
    """
    перебирає заздалегідь визначену сітку гіперпараметрів
    """
    print("\n" + "=" * 50)

    #1 виділяємо вектор ознак X та цільової змінної y
    X = df[features].copy()
    y = df[target_column].astype(int)

    #конвертуємо всі категоріальні стовпчики у рядковий формат
    #пропуски замінюємо на nan
    for col in cat_features:
        if col in X.columns:
            X[col] = X[col].astype(str).fillna('nan')

    #2 розбиваємо вибірки на тренувальну та тестову у співвідношенні 80/20
    # random_state=42 генератор випадкових чисел
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )
    #рахуємо кількість шахрайських транзакцій в усій базі та в тренувальній вибірці
    total_fraud = (y == 1).sum()
    train_fraud = (y_train == 1).sum()

    print(f" Загальна кількість рядків у таблиці: {len(df)}")
    print(f" Знайдено фроду: {total_fraud}")
    print(f" Знайдено фроду: {train_fraud}")


    ''' оскільки фрод трапляється дуже рідко, моделі важко навчатися, 
    тому розраховуємо спеціальну вагу позитивного класу scale_pos_weight'''
    if train_fraud > 0:
        #вага фроду = кількість легітимних транзакцій / кількість шахрайських
        fraud_weight = (y_train == 0).sum() / train_fraud
        metric_to_use = 'AUC'
    else:

        print("ПОПЕРЕДЖЕННЯ: 0 одиниць у тренувальній вибірці!")
        fraud_weight = 1.0
        metric_to_use = 'Accuracy'  # AUC не працює, якщо немає одиниць

    # пакуємо дані у внутрішній формат CatBoost — Pool
    # він обробляє категоріальні текстові ознаки без стороннього кодування
    train_pool = Pool(data=X_train, label=y_train, cat_features=cat_features)

    # ініціалізація базової моделі
    base_model = CatBoostClassifier(
        iterations=150,  # зменшили для швидкості тесту
        scale_pos_weight=fraud_weight,
        eval_metric=metric_to_use,
        random_seed=42,
        verbose=False
    )

    # сітка параметрів
    param_grid = {
        'depth': [6, 8, 10, 12],
        'learning_rate': [0.03, 0.05, 0.1, 0.15]
    }

    print(f"[ПРОЦЕС] Тестування комбінацій параметрів...")

    # запуск Grid Search без крос-валідації,
    # коли кожна комбінація параметрів перевіряється всього один раз на окремому шматочку даних,
    # що економить купу часу та обчислювальних сил
    grid_search_result = base_model.grid_search(
        param_grid,
        X=train_pool,
        plot=False,
        refit=False
    )

    best_params = grid_search_result['params']
    print("\n" + "=" * 50)
    print(f"НАЙКРАЩІ ГІПЕРПАРАМЕТРИ:")
    print(f"depth: {best_params.get('depth')}")
    print(f"learning_rate: {best_params.get('learning_rate')}")
    print("=" * 50 + "\n")

    return best_params