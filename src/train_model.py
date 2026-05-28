from catboost import CatBoostClassifier
from src.config import FEATURES, CAT_FEATURES, TARGET


def train_model(df):
    # сортуємо
    df = df.sort_values('order_created_at')

    # виділяємо з загального датасету лише ті FEATURES,
    # які були затверджені в config.py як інформативні для навчання моделі
    X = df[FEATURES]
    X[CAT_FEATURES] = X[CAT_FEATURES].astype(str).fillna('nan')
    y = df[TARGET].astype(int)


    # вчимося на минулому, тестуємо на майбутньому
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # рахуємо вагу класів (фрод зазвичай рідкісний)
    # це допоможе моделі не ігнорувати шахраїв
    fraud_weight = (y == 0).sum() / (y == 1).sum()

    model = CatBoostClassifier(
        iterations=2000,                # early_stopping зупинить, коли треба
        learning_rate=0.05,             # менший рейт — точніша настройка, але довше вчиться
        depth=10,                       # 10 було обрано після оптимізація гіперпараметрів
        l2_leaf_reg=5,                  # захист від перенавчання
        scale_pos_weight=fraud_weight,  # кажемо моделі, що фрод важливіший
        eval_metric='AUC',
        use_best_model=True,            # залишити ваги з кращої ітерації
        random_seed=42,
        verbose=100
    )

    # запускаємо тренування моделі
    model.fit(
        X_train, y_train,
        cat_features=CAT_FEATURES,
        eval_set=(X_test, y_test),
        # якщо протягом 100 ітерацій поспіль якість моделі на тестовому наборі eval_set перестане покращуватися,
        # алгоритм автоматично зупинить навчання
        # це економить час процесора та гарантує вибір найкращої моделі
        early_stopping_rounds=100
    )

    return model, X_test, y_test
