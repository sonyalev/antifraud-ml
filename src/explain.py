import os
import json
import time
import pandas as pd
import numpy as np
import shap
from catboost import CatBoostClassifier
from src.config import FEATURES, CAT_FEATURES, NUM_FEATURES


def force_clean_types(row_dict, features_list, num_cols, cat_cols):
    cleaned = {}

    # 1 обробка числових ознак
    for col in num_cols:
        if col in features_list:
            val = row_dict.get(col, 0)
            try:
                cleaned[col] = float(pd.to_numeric(val, errors='coerce'))
                if np.isnan(cleaned[col]):
                    cleaned[col] = 0.0
            except:
                cleaned[col] = 0.0

    # 2 обробка категоріальних ознак
    for col in cat_cols:
        if col in features_list:
            val = row_dict.get(col, 'unknown')
            if pd.isna(val) or val == 'nan' or val == '<null>':
                cleaned[col] = 'unknown'
            else:
                try:
                    float_val = float(val)
                    if float_val.is_integer():
                        cleaned[col] = str(int(float_val))
                    else:
                        cleaned[col] = str(val)
                except (ValueError, TypeError):
                    cleaned[col] = str(val)

    for f in features_list:
        if f not in cleaned:
            cleaned[f] = 'unknown' if f in cat_cols else 0.0

    X_single = pd.DataFrame([cleaned])
    for col in cat_cols:
        if col in X_single.columns:
            X_single[col] = X_single[col].astype(str)

    return X_single[features_list]


def explain_single_transaction(row_data, model, features_list=FEATURES, num_cols=NUM_FEATURES, cat_cols=CAT_FEATURES):
    """
    Функція для оцінки транзакції, розрахунку SHAP та генерації правил
    """
    # перетворюємо в dict, якщо прийшов рядок датафрейму
    if isinstance(row_data, pd.Series):
        row_dict = row_data.to_dict()
    else:
        row_dict = row_data

    # очищаємо типи даних за допомогою force_clean_types
    X_single = force_clean_types(row_dict, features_list, NUM_FEATURES, CAT_FEATURES)

    # 1 рахуємо скоринг
    prob = model.predict_proba(X_single)[0][1]

    output = {
        "ml_score": float(prob),
        "risk_factors": [],
        "suggested_rule": None
    }

    # 2 розрахунок SHAP
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X_single)
        feature_importance = dict(zip(features_list, shap_values.values[0]))

        # відбираємо ознаки, що підвищували ризик (вага > 0)
        risk_factors = [item for item in feature_importance.items() if item[1] > 0]
        risk_factors = sorted(risk_factors, key=lambda x: x[1], reverse=True)[:3]

        if not risk_factors:
            risk_factors = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)[:3]

        for feature, shap_val in risk_factors:
            actual_value = X_single[feature].values[0]
            output["risk_factors"].append({
                "feature": feature,
                "value": str(actual_value),
                "shap_value": float(shap_val)
            })

        # 3 автогенерація JSON-правила
        if risk_factors:
            main_feature, _ = risk_factors[0]
            act_val = X_single[main_feature].values[0]

            suggested_rule = {
                "rule_id": f"AUTO_SHAP_{main_feature.upper()}_{int(time.time()) % 1000}",
                "description": f"Згенероване правило на основі аналізу SHAP для {main_feature}",
                "status": "active",
                "condition": {
                    "feature": main_feature,
                    "op": ">=" if main_feature in num_cols else "==",
                    "value": float(act_val) if main_feature in num_cols else str(act_val)
                }
            }
            output["suggested_rule"] = suggested_rule

    except Exception as e:
        # ЗАХИСТ: Якщо SHAP видає баг з Pandas Series, використовуємо внутрішню важливість CatBoost
        try:
            raw_importances = model.get_feature_importance()
            fi = dict(zip(features_list, raw_importances))
            top_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:3]

            for feature, val in top_fi:
                actual_value = X_single[feature].values[0]
                output["risk_factors"].append({
                    "feature": feature,
                    "value": str(actual_value),
                    "shap_value": float(val / 100.0)
                })

            main_feature = top_fi[0][0]
            act_val = X_single[main_feature].values[0]
            output["suggested_rule"] = {
                "rule_id": f"AUTO_FI_{main_feature.upper()}_{int(time.time()) % 1000}",
                "description": f"правило на основі важливості ознак CatBoost для {main_feature}",
                "status": "active",
                "condition": {
                    "feature": main_feature,
                    "op": ">=" if main_feature in num_cols else "==",
                    "value": float(act_val) if main_feature in num_cols else str(act_val)
                }
            }
        except:
            pass

    return output