import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Налаштування стилю
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 13,
    'axes.titlesize': 15
})

SOURCE_COL = 'error_code'
TYPE_COL = 'transaction_type'

print("Завантаження даних...")
df = pd.read_csv('data/train.csv', usecols=[SOURCE_COL, TYPE_COL])

print("Попередня обробка та фільтрація помилок...")
df[TYPE_COL] = df[TYPE_COL].astype(str).str.strip()
# Замінюємо NaN на '0' (успішно) для зручності фільтрації
df[SOURCE_COL] = df[SOURCE_COL].fillna('0').astype(str).str.strip()

# Нас цікавлять ТІЛЬКИ помилки (все, що не '0')
df_errors = df[df[SOURCE_COL] != '0'].copy()

print("Визначення ТОП-5 найчастіших помилок для кожної категорії...")
# Знаходимо найпопулярніші коди помилок загалом, щоб графік не був перевантажений
top_errors = df_errors[SOURCE_COL].value_counts().head(5).index.tolist()
df_errors_filtered = df_errors[df_errors[SOURCE_COL].isin(top_errors)].copy()

print("Розрахунок співвідношення помилок...")
# Рахуємо відсоткову частку кожної помилки всередині свого типу транзакції
error_distribution = (
    df_errors_filtered.groupby(TYPE_COL)[SOURCE_COL]
    .value_counts(normalize=True)
    .rename('percentage')
    .reset_index()
)
error_distribution['percentage'] *= 100

# 2. Ініціалізація графіка (горизонтальний формат зручніший для читання кодів)
plt.figure(figsize=(11, 7))

# Будуємо графік
ax = sns.barplot(
    x='percentage',
    y=TYPE_COL,
    hue=SOURCE_COL,
    data=error_distribution,
    palette='viridis'  # Сучасна наукова палітра з офіційного гайду Seaborn
)

# 3. Академічне оформлення
plt.title('Деталізація та співвідношення ТОП-5 кодів помилок за типами транзакцій', pad=20, fontweight='bold')
plt.xlabel('Частка від загальної кількості помилок у категорії (%)', labelpad=10)
plt.ylabel('Тип транзакції', labelpad=10)
plt.legend(title='Код помилки (error_code)', loc='lower right')

# 4. Додаємо мітки з відсотками всередині або поруч зі стовпчиками
for p in ax.patches:
    width = p.get_width()
    if width > 1.0:  # Виводимо мітки тільки для помітних стовпчиків (>1%)
        ax.text(
            width + 0.5,
            p.get_y() + p.get_height() / 2.,
            f"{width:.1f}%",
            ha='left', va='center', fontsize=9, fontweight='bold'
        )

plt.tight_layout()

# 5. Збереження результату
plt.savefig('error_code_breakdown.png', dpi=300)
plt.show()

print("Графік деталізації помилок успішно збережено як 'error_code_breakdown.png'!")