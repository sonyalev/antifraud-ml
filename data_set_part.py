import pandas as pd

input_file = 'data/train.csv'
train_size = 150000  # Перші 40к для навчання
live_size = 20   # Наступні 10к для імітації "живого" потоку

#  набір з 0 по 40,000
df_train_var1 = pd.read_csv(input_file, nrows=train_size)
df_train_var1.to_csv('data/dat_150000.csv', index=False)

# з 40,001 по 50,000
# skiprows=[i for i in range(1, train_size + 1)] — пропускаємо вже зчитані рядки
# але залишаємо заголовок (index 0)
df_live = pd.read_csv(input_file, skiprows=range(1, train_size + 1), nrows=live_size)
df_live.to_csv('data/dat_20.csv', index=False)


