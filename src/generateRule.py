import json
import numpy as np


def generate_suggested_rule(risk_factors, tx_data):
    """
    Генерує JSON-структуру нового правила на основі головного фактора ризику
    """
    # якщо список факторів ризику не містить жодного елемента,
    # генерація правила є неможливою, тому функція достроково припиняє роботу й повертає None
    if not risk_factors:
        return None

    #беремо топ-1 фактор, який найбільше вплинув на високий ризик
    main_feature, _ = risk_factors[0]
    #звертаємося до DataFrame поточної транзакції tx_data
    #за назвою головної фічі та через .values[0] витягуємо її реальне текстове або числове значення
    actual_value = tx_data[main_feature].values[0]

    #шаблон підказки правила
    suggested_rule = {
        "rule_id": f"AUTO_SHAP_{main_feature.upper()}_{int(np.random.randint(100, 999))}",
        "description": f"Автоматично згенероване правило на основі аналізу аномального значення {main_feature}",
        "status": "active",
        "condition": {}
    }

    #логіка автоматичного вибору оператора залежно від типу даних ознаки
    if isinstance(actual_value, (int, float, np.number)):
        #якщо ознака числова, наприклад, велика сума або багато спроб у каскаді
        suggested_rule["condition"] = {
            "feature": main_feature,
            "operator": ">=",
            "value": float(actual_value)
        }
    else:
        #якщо ознака категоріальна, наприклад, конкретна підозріла країна ip_country чи psp_id
        suggested_rule["condition"] = {
            "feature": main_feature,
            "operator": "==",
            "value": str(actual_value)
        }

    return json.dumps(suggested_rule, indent=4, ensure_ascii=False)