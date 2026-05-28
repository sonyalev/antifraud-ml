import pandas as pd
import os

# 1. Прописуємо шляхи до папки з даними
data_dir = r"/data"
test_path = os.path.join(data_dir, "test.csv")
secret_path = os.path.join(data_dir, "test_labels_secret.csv")

print("⏳ Завантаження датасетів...")
# Завантажуємо основний тест та секретні мітки
df_test = pd.read_csv(test_path)
df_secret = pd.read_csv(secret_path)

# 2. Очищення psp_order_id в обох файлах (перетворення на рядок, прибирання пробілів)
df_test['psp_order_id'] = df_test['psp_order_id'].astype(str).str.strip()

# У секретному файлі розділяємо значення за комою та беремо лише ліву частину (перший елемент)
# Це перетворить "1317034493699c1ac6898c5,d047e..." на просто "1317034493699c1ac6898c5"
df_secret['psp_order_id'] = df_secret['psp_order_id'].astype(str).apply(lambda x: x.split(',')[0].strip())

# Переконуємося, що в таргеті залишаються тільки потрібні нам колонки для злиття
df_secret_clean = df_secret[['psp_order_id', 'is_success']].drop_duplicates(subset=['psp_order_id'])

print("🔄 Об'єднання таблиць за ключем psp_order_id...")
# За допомогою left join додаємо стовпчик is_success до основного тестового датасету
df_merged = pd.merge(df_test, df_secret_clean, on='psp_order_id', how='left')

# 3. Перевірка результату
print("────────────────────────────────────────────────────────────")
print(f"Кількість рядків в оригінальному test: {len(df_test)}")
print(f"Кількість рядків після об'єднання:      {len(df_merged)}")
print(f"Кількість успішно знайдених міток:     {df_merged['is_success'].notna().sum()}")
print("────────────────────────────────────────────────────────────")

# 4. Збереження результату
# Можна перезаписати старий test.csv або створити новий (наприклад, test_with_labels.csv)
output_path = os.path.join(data_dir, "test_merge.csv")
df_merged.to_csv(output_path, index=False)

print(f"🎉 Новий датасет успішно створено та збережено тут:\n{output_path}")