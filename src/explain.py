import time
import pandas as pd
import numpy as np
import shap
from src.config import FEATURES, CAT_FEATURES, NUM_FEATURES


def force_clean_types(row_dict, features_list, num_cols, cat_cols):
    cleaned = {}
    ''' Функція для очищення даних'''

    # 1 обробка числових ознак
    for col in num_cols:
        if col in features_list:
            val = row_dict.get(col, 0)
            try:
                #якщо не числове значення замінюємо його на nan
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
                #усі ці пусті значення заміюємо на unknown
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
            X_single[col] = X_single[col].astype(str)   #до тексту переводимо

    return X_single[features_list]


def explain_single_transaction(row_data, model, features_list=FEATURES, num_cols=NUM_FEATURES, cat_cols=CAT_FEATURES):
    """
    Функція для оцінки транзакції, розрахунку SHAP та генерації правил
    """
    #перетворюємо в dict, якщо прийшов рядок датафрейму
    if isinstance(row_data, pd.Series):
        row_dict = row_data.to_dict()
    else:
        row_dict = row_data

    #очищаємо типи даних за допомогою force_clean_types
    X_single = force_clean_types(row_dict, features_list, NUM_FEATURES, CAT_FEATURES)

    # 1 рахуємо ml-score
    prob = model.predict_proba(X_single)[0][1]

    output = {
        "ml_score": float(prob),
        "risk_factors": [],
        "suggested_rule": None
    }

    # 2 розрахунок SHAP
    try:
        explainer = shap.TreeExplainer(model) #створюємо об'єкт пояснювача
        shap_values = explainer(X_single) #проганяємо транзакцію через пояснювач
        feature_importance = dict(zip(features_list, shap_values.values[0])) #у словник

        #відбираємо ознаки, що підвищували ризик (if item[1] вага > 0)
        risk_factors = [item for item in feature_importance.items() if item[1] > 0]
        risk_factors = sorted(risk_factors, key=lambda x: x[1], reverse=True)[:3]

        '''тут реалізуємо гарантоване виведення інтерпретації
         якщо в транзакції немає явних аномалій або загрози шахрайства, система все одно виділить три чинники, які мали найбільший 
        логічний вплив на формування фінального рішення моделі'''
        if not risk_factors:
            risk_factors = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)[:3]


        for feature, shap_val in risk_factors:
            actual_value = X_single[feature].values[0]
            output["risk_factors"].append({
                "feature": feature,
                "value": str(actual_value),
                "shap_value": float(shap_val)
            })

        # 3 генерація JSON-правила
        if risk_factors:
            main_feature, _ = risk_factors[0] #вибираємо першого з чинників ризиків
            act_val = X_single[main_feature].values[0] #дістаємо реальне значення цієї ознаки з транзакції

            #струкутура підказки правила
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

        ''' цей блок на випадок помилки, якщо щось піде не так'''
    except Exception as e:
        try:
            #дістає з пам 'яті моделі рейтинг ознак, який вона вивчила за весь час тренування
            raw_importances = model.get_feature_importance()
            #склеюємо список назв з з числовими коефіцієнтами важливості
            # та трансформуємо отриманий результат у словник
            fi = dict(zip(features_list, raw_importances))
            #сортуємо ознаки за спаданням їхнього впливу - від найбільшого до найменшого
            # і за допомогою механізму зрізів відбираємо топ-3 головні чинники ризику
            top_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:3]

            for feature, val in top_fi:
                actual_value = X_single[feature].values[0]
                output["risk_factors"].append({
                    "feature": feature,
                    "value": str(actual_value),
                    "shap_value": float(val / 100.0)
                })

            #сформований словник до фінального масиву ризик-факторів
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