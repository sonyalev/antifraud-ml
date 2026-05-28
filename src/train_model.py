from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from src.config import FEATURES, CAT_FEATURES, TARGET


def train_model(df):
    df = df.sort_values('order_created_at')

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
        learning_rate=0.05,             # менший рейт — точніша настройка (але довше вчиться)
        depth=10,                        # глибина 6-8 — оптимально. 10+ часто веде до перенавчання
        l2_leaf_reg=5,                  # захист від перенавчання
        scale_pos_weight=fraud_weight,  # ВАЖЛИВО: кажемо моделі, що фрод важливіший
        eval_metric='AUC',
        use_best_model=True,            # залишити ваги з кращої ітерації
        random_seed=42,
        verbose=100
    )

    model.fit(
        X_train, y_train,
        cat_features=CAT_FEATURES,
        eval_set=(X_test, y_test),
        early_stopping_rounds=100
    )

    # model.save_model('models/v1.cbm')
    return model, X_test, y_test
