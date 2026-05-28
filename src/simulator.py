import json
import pandas as pd
import time


class AntiFraudSimulator:
    def __init__(self, global_rules_path, custom_rules_path):
        """Зберігаємо шляхи до файлів для динамічного зчитування"""
        self.global_rules_path = global_rules_path
        self.custom_rules_path = custom_rules_path

    def _load_rules(self):
        """Зчитуємо правила з диска перед кожною транзакцією"""
        try:
            with open(self.global_rules_path, 'r', encoding='utf-8') as f:
                global_rules = json.load(f)
            with open(self.custom_rules_path, 'r', encoding='utf-8') as f:
                custom_rules = json.load(f)
            return global_rules, custom_rules
        except (json.JSONDecodeError, FileNotFoundError):
            return {}, {}

    def evaluate_rule_group(self, row, group, group_name):
        """Функція обробки правил"""
        #якщо в ризик рул групі не присутній статус, що правило активне, то пропускаємо і йдемо далі
        if not group.get("active", False):
            return "ALLOW", None

        #ідемо по зазначеним шопам, якщо там не написано нічого,
        #то правила будуть глобальгими - тобто застосовуватись до всіх мечантів
        target_shops = group.get("target_shops", [])
        if target_shops:
            current_shop = str(row.get("shop_id", ""))
            if current_shop not in [str(s) for s in target_shops]:
                return "ALLOW", None

        #заходимо в цикл, в якому вже розбиратимемо кожне правило
        for rule in group.get("rules", []): #по черзі проходимось по кожному правилу
            conditions = rule.get("conditions", []) #дістаємо умови правила
            logic = rule.get("logic", "OR") #дістаємо оператор
            results = []

            for cond in conditions:  #проходимось по кожній умові
                feature = cond["feature"]
                op = cond["op"]
                value = cond["value"]

                #приводимо значення до регістрів щоб зробити пошук
                current_val = row.get(feature, None)
                if current_val is None:
                    # Шукаємо альтернативні варіанти написання в row
                    current_val = row.get(feature.lower(), row.get(feature.upper(), None))

                if current_val is None:
                    results.append(False) #немає значення - записали false і пішли далі
                    continue

                #тут визначаємо всі доступні оператори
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
                elif op == ">=":
                    try:
                        res = float(current_val) >= float(value)
                    except (ValueError, TypeError):
                        res = False
                elif op == "<=":
                    try:
                        res = float(current_val) <= float(value)
                    except (ValueError, TypeError):
                        res = False
                else:
                    res = False
                results.append(res)
            #results - тут результати перевірок умов
            #тут визначено і конкатенацію і дизюнкцію,
            #хоча у правилах будемо завжди використовувати дизюнкцію and
            is_triggered = any(results) if logic == "OR" else all(results)
            if is_triggered:
                return rule.get("action", "REVIEW"), f"{group_name}: {rule.get('description')}"

            ''' rule.get("action", "REVIEW"): програма дивиться в JSON на поле "action" 
            і вона поверне відповідний статус який там є
            але якщо забули вказати  дію, то за замовчуванням буде - REVIEW '''

        return "ALLOW", None

    def run_simulation(self, df, model=None, features_list=None, delay=2):
        print(f"\n\n ІМІТАЦІЯ ТРАНЗАКЦІЙ")
        print("*" * 60)

        final_results = []

        for idx, row in df.iterrows():
            #копія рядка, щоб безпечно додавати нові фічі
            row_working = row.copy()

            # 1 завантажуємо правила на початку кожної транзакції
            global_rules, custom_rules = self._load_rules()

            print(f"{str(row_working.get('psp_order_id', 'N/A'))}")

            #початкові значення рішення за замовчуванням
            decision = "ALLOW"
            reason = "Pass"

            # КРОК 1 ОБЧИСЛЕННЯ ML RISK SCORE
            ml_risk_score = "N/A"
            prob = 0.0

            #дивимось чи передали модель і список ознак по яким вона вчилася
            if model is not None and features_list is not None:
                row_features = {f: row_working.get(f, 0) for f in features_list} #відбираємо потрібні ознаки на яикх можель вчилася
                X_single = pd.DataFrame([row_features]) #у формат таблиці
                for col in X_single.columns: #підправляємо формати
                    if X_single[col].dtype == 'object':
                        X_single[col] = X_single[col].astype(str).fillna('unknown')

                #результат моделі в вигляді [[легітимна, фрод]]
                prob = model.predict_proba(X_single)[0][1]
                ml_risk_score = f"{prob:.4f}"

                #додаємо обчислений скор як нове значення в транзакцію, записуємо і в нижньому, і в верхньому регістрі для захисту від помилок
                row_working['ml_risk_score'] = prob
                row_working['ML_RISK_SCORE'] = prob

                #тут встановлюємо поріг, при перетині якого буде показуватись аналіз SHAP
                if prob >= 0.80:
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

            # 2 Глобальні правила
            for group_key, group_data in global_rules.items():
                res_dec, res_reas = self.evaluate_rule_group(row_working, group_data, group_key)
                if res_dec != "ALLOW":
                    decision, reason = res_dec, res_reas
                    break

            #3 кастомні правила
            if decision == "ALLOW":
                for group_key, group_data in custom_rules.items():
                    res_dec, res_reas = self.evaluate_rule_group(row_working, group_data, group_key)
                    if res_dec != "ALLOW":
                        decision, reason = res_dec, res_reas
                        break

            if decision == "BLOCK":
                status_icon = "🔴"
            elif decision in ["REVIEW"]:
                status_icon = "🔶"
            elif decision in ["Force3DS"]:
                status_icon = "🔵"
            else:
                status_icon = ""

            real_success = row_working.get('is_success', 'N/A')
            error_code = row_working.get('error_code', 'N/A')

            #формуємо перший рядок для гарного вивиоду
            log_line_1 = f"   {status_icon} RESULT: {decision:<7}"
            if reason != "Pass":
                log_line_1 += f" | REASON: {reason}"

            log_line_2 = f"   Risk Score: {ml_risk_score} | Real Success: {real_success}"
            if error_code != "no_error" and pd.notna(error_code):
                log_line_2 += f" | Error code: {error_code}"

            shop_id = row_working.get('shop_id', 'N/A')
            card_country = row_working.get('card_country', row_working.get('bin_country', 'N/A'))
            ip_country = row_working.get('client_country', row_working.get('ip_country', 'N/A'))
            bank_name = row_working.get('bank', 'N/A')
            amount = row_working.get('amount', 'N/A')
            transaction_type = row_working.get('transaction_type', row_working.get('transaction_type', ''))
            token_type = row_working.get('token_type', '').strip()
            is_secured = row_working.get('is_secured', ' ')
            cardbrand = row_working.get('cardbrand', ' ')

            if token_type.lower() in ['unknown', '', 'none', 'n/a']:
                token_type = ""
            else:
                token_type = f" {token_type}"
            customer_account_id = row_working.get('customer_account_id', row_working.get('customer_account_id', 'N/A'))


            log_line_3 = (
                f"   shop: {shop_id} | {transaction_type} {token_type} | {amount}$ | Country BIN: {card_country} | IP: {ip_country}"
                f" | {bank_name} | {cardbrand} | Is secured: {is_secured}"
                f"\n   customer account: {customer_account_id}"
            )

            # Виводимо очищені рядки в консоль
            print(log_line_1)
            print(log_line_2)
            print(log_line_3)
            print("─" * 133)

            final_results.append({
                'psp_order_id': row_working.get('psp_order_id'),
                'decision': decision,
                'reason': reason,
                'ml_score': ml_risk_score,
                'is_success': real_success
            })
            #робимо паузу перед наступною транзакцією
            if delay > 0:
                time.sleep(delay)

        report_df = pd.DataFrame(final_results)
        return report_df