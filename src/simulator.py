import json
import pandas as pd
import time


class AntiFraudSimulator:
    def __init__(self, global_rules_path, custom_rules_path):
        """Зберігаємо лише шляхи до файлів для динамічного зчитування"""
        self.global_rules_path = global_rules_path
        self.custom_rules_path = custom_rules_path

    def _load_rules(self):
        """Метод для зчитування правил з диска 'на льоту'"""
        try:
            with open(self.global_rules_path, 'r', encoding='utf-8') as f:
                global_rules = json.load(f)
            with open(self.custom_rules_path, 'r', encoding='utf-8') as f:
                custom_rules = json.load(f)
            return global_rules, custom_rules
        except (json.JSONDecodeError, FileNotFoundError):
            return {}, {}

    def evaluate_rule_group(self, row, group, group_name):
        """функція перевірки групи правил"""
        if not group.get("active", False):
            return "ALLOW", None

        target_shops = group.get("target_shops", [])
        if target_shops:
            current_shop = str(row.get("shop_id", ""))
            if current_shop not in [str(s) for s in target_shops]:
                return "ALLOW", None

        for rule in group.get("rules", []):
            conditions = rule.get("conditions", [])
            logic = rule.get("logic", "OR")
            results = []

            for cond in conditions:
                feature = cond["feature"]
                op = cond["op"]
                value = cond["value"]

                # Приводимо назву фічі до нижнього регістру для надійності
                current_val = row.get(feature, None)
                if current_val is None:
                    # Шукаємо альтернативні варіанти написання в row
                    current_val = row.get(feature.lower(), row.get(feature.upper(), None))

                if current_val is None:
                    results.append(False)
                    continue

                if op == "in":
                    val_str = str(current_val).upper()
                    allowed_list = [str(v).upper() for v in value]
                    res = any(v in val_str for v in allowed_list)
                elif op == "==":
                    res = str(current_val).upper() == str(value).upper()
                elif op == ">":
                    res = float(current_val) > float(value)
                elif op == "<":
                    res = float(current_val) < float(value)
                else:
                    res = False
                results.append(res)

            is_triggered = any(results) if logic == "OR" else all(results)
            if is_triggered:
                return rule.get("action", "BLOCK"), f"{group_name}: {rule.get('description')}"

        return "ALLOW", None

    def run_simulation(self, df, model=None, features_list=None, delay=2):
        print(f" ІМІТАЦІЯ ТРАНЗАКЦІЙ")
        print("-" * 60)

        final_results = []

        for idx, row in df.iterrows():
            # Створюємо копію рядка, щоб безпечно додавати нові фічі
            row_working = row.copy()

            # 1. Завантажуємо свіжі правила з диска на початку кожної транзакції
            global_rules, custom_rules = self._load_rules()

            print(f"{str(row_working.get('psp_order_id', 'N/A'))}")

            # Початкові значення рішення за замовчуванням
            decision = "ALLOW"
            reason = "Pass"

            # ------------------------------------------------------------
            # КРОК 1: ОБЧИСЛЕННЯ ML RISK SCORE (ТЕПЕР ПЕРШИМ КРОКОМ!)
            # ------------------------------------------------------------
            ml_risk_score = "N/A"
            prob = 0.0

            if model is not None and features_list is not None:
                row_features = {f: row_working.get(f, 0) for f in features_list}
                X_single = pd.DataFrame([row_features])
                for col in X_single.columns:
                    if X_single[col].dtype == 'object':
                        X_single[col] = X_single[col].astype(str).fillna('unknown')

                prob = model.predict_proba(X_single)[0][1]
                ml_risk_score = f"{prob:.4f}"

                # !!! НАЙВАЖЛИВІШИЙ МОМЕНТ !!!
                # Додаємо обчислений скор як нову фічу в транзакцію.
                # Записуємо і в нижньому, і в верхньому регістрі для захисту від багів порівняння.
                row_working['ml_risk_score'] = prob
                row_working['ML_RISK_SCORE'] = prob

                # Якщо поріг високий (>= 0.70), просто показуємо аналіз SHAP в консолі
                if prob >= 0.70:
                    from src.explain import explain_single_transaction
                    analysis_result = explain_single_transaction(row_working, model, features_list)

                    print(f"\n     ML-score: {prob * 100:.2f}%")
                    print("    Головні чинники формування ML-score")

                    for factor in analysis_result.get("risk_factors", []):
                        print(
                            f"          [{factor['feature']}] = {factor['value']} (внесок: +{factor['shap_value']:.4f})")

                    if analysis_result.get("suggested_rule"):
                        print("      рекомендоване JSON-правило:")
                        print(json.dumps(analysis_result["suggested_rule"], indent=8, ensure_ascii=False))
                        print()

            # ------------------------------------------------------------
            # КРОК 2: ПЕРЕВІРКА ГЛОБАЛЬНИХ ПРАВИЛ
            # ------------------------------------------------------------
            for group_key, group_data in global_rules.items():
                res_dec, res_reas = self.evaluate_rule_group(row_working, group_data, group_key)
                if res_dec != "ALLOW":  # Якщо зловили BLOCK, REVIEW або 3DS — зупиняємося
                    decision, reason = res_dec, res_reas
                    break

            # ------------------------------------------------------------
            # КРОК 3: ПЕРЕВІРКА КАСТОМНИХ ПРАВИЛ (Твоє high_risk_score_policy відпрацює тут)
            # ------------------------------------------------------------
            if decision == "ALLOW":
                for group_key, group_data in custom_rules.items():
                    res_dec, res_reas = self.evaluate_rule_group(row_working, group_data, group_key)
                    if res_dec != "ALLOW":
                        decision, reason = res_dec, res_reas
                        break

            # ------------------------------------------------------------
            # КРОК 4: ВІЗУАЛІЗАЦІЯ СТАТУСІВ ТА ЗБЕРЕЖЕННЯ
            # ------------------------------------------------------------
            if decision == "BLOCK":
                status_icon = "🔴"
            elif decision in ["REVIEW"]:
                status_icon = "🔶"
            elif decision in ["3DS"]:
                status_icon = "🔵"
            else:
                status_icon = "🟢"

            real_success = row_working.get('is_success', 'N/A')

            print(f"   {status_icon} RESULT: {decision:<7} | REASON: {reason}")
            print(
                f"   Risk Score: {ml_risk_score} | Real Success: {real_success} | Error code: {row_working.get('error_code', 'N/A')}")
            print("-" * 60)

            final_results.append({
                'psp_order_id': row_working.get('psp_order_id'),
                'decision': decision,
                'reason': reason,
                'ml_score': ml_risk_score,
                'is_success': real_success
            })

            if delay > 0:
                time.sleep(delay)

        report_df = pd.DataFrame(final_results)
        return report_df