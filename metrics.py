import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score, confusion_matrix
)

# ============================================================
# ТВОЯ СТРУКТУРА ДАНИХ (ПОВНІСТЮ ЗБІГАЄТЬСЯ З НАВЧАННЯМ)
# ============================================================
TARGET = 'antifraud_applied'

NUM_FEATURES = [
    'tx_count_24h', 'unique_cards_per_ca_7d', 'unique_countries_24h',
    'unique_bin_countries_24h', 'time_since_last_tx', 'cascade_number',
    'amount', 'card_exp_relative_scaled', 'tx_hour', 'tx_dayofweek',
    'customer_historical_tx_count', 'is_new_customer'
]

CAT_FEATURES = [
    'is_country_match', 'is_bot_suspicious', 'shop_id', 'transaction_type',
    'merchant_token_type', 'settle_interval', 'is_subscription', 'platform',
    'is_secured', 'token_type', 'currency', 'ip_country', 'state', 'city',
    'device', 'psp_id', 'acquiring_bank_id', 'mcc_id', 'is_payfac',
    'cardbrand', 'cardtype', 'bank', 'card_country', 'card_pan_type', 'payment_source'
]

FEATURES = NUM_FEATURES + CAT_FEATURES

# ============================================================
# 1. ЗАВАНТАЖЕННЯ ОБРОБЛЕНОГО ТЕСТОВОГО ДАТАСЕТУ
# ============================================================
df_processed = pd.read_csv('data/t_test.csv')

# Заповнюємо пропуски в категоріальних ознаках пустими рядками (важливо для CatBoost)
df_processed[CAT_FEATURES] = df_processed[CAT_FEATURES].fillna("missing")

# ============================================================
# 3. ВИДІЛЕННЯ ОЗНАК ТА ЦІЛЬОВОЇ ЗМІННОЇ
# ============================================================
# Беремо ТІЛЬКИ ті колонки, які є у списку FEATURES
X_test = df_processed[FEATURES]
y_test = df_processed[TARGET]

# ============================================================
# 4. ЗАВАНТАЖЕННЯ НАВЧЕНОЇ МОДЕЛІ ТА ОТРИМАННЯ ПРОГНОЗІВ
# ============================================================
model_catboost = CatBoostClassifier()
model_catboost.load_model("models/v_01.cbm")

# Створюємо спеціальну структуру даних CatBoost Pool із вказанням категоріальних ознак
test_pool = Pool(data=X_test, label=y_test, cat_features=CAT_FEATURES)

# Отримуємо чистий Risk Score (ймовірність від 0 до 1)
risk_scores = model_catboost.predict_proba(test_pool)[:, 1]

# Твій поріг чутливості тау
tau = 0.95
y_pred = (risk_scores >= tau).astype(int)

# ============================================================
# 5. РОЗРАХУНОК ТА ВИВЕДЕННЯ АНТИФРОД-МЕТРИК
# ============================================================
roc_auc = roc_auc_score(y_test, risk_scores)
pr_auc = average_precision_score(y_test, risk_scores)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("=" * 60)
print("   РЕЗУЛЬТАТИ ВАЛІДАЦІЇ АНТИФРОД-МОДЕЛІ НА НОВИХ ДАНИХ   ")
print("=" * 60)
print(f"ROC-AUC Score       : {roc_auc:.4f}")
print(f"PR-AUC Score (AP)   : {pr_auc:.4f}")
print(f"Precision (Точність) : {precision:.4f}")
print(f"Recall (Повнота)    : {recall:.4f}")
print(f"F1-Score            : {f1:.4f}")
print("=" * 60)

# ============================================================
# 6. ВІЗУАЛІЗАЦІЯ МАТРИЦІ ПОМИЛОК (CONFUSION MATRIX)
# ============================================================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Легітимні (0)", "Шахрайські (1)"],
    yticklabels=["Легітимні (0)", "Шахрайські (1)"]
)
plt.title(f"Матриця помилок на тестовому датасеті (tau = {tau})")
plt.ylabel("Фактичний клас")
plt.xlabel("Прогноз моделі")
plt.tight_layout()

# Зберігаємо графік для диплома
plt.savefig("validation_confusion_matrix.png", dpi=300)
plt.show()