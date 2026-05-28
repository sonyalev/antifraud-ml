import numpy as np
import pandas as pd


def add_velocity_features(df):
    df['order_created_at'] = pd.to_datetime(df['order_created_at'], errors='coerce')
    df = df.sort_values('order_created_at') #обовязково сортуємо

    # унікальний ключ для кожного рядка
    df['unique_time'] = df['order_created_at'] + pd.to_timedelta(np.arange(len(df)), unit='us')
    df = df.set_index('unique_time')

    # 1
    print("\ntx_count_24h")
    # зберігаємо результат у Series з правильним індексом
    res1 = df.groupby('customer_account_id').rolling('24h')['psp_order_id'].count()
    df['tx_count_24h'] = res1.reset_index(level=0, drop=True)

    # 2
    print("\nunique_cards_per_ca_7d")
    # факторизуємо, щоб коректно оброблювалось rolling
    df['card_id_numeric'] = pd.factorize(df['card_id'])[0]
    res2 = df.groupby('customer_account_id').rolling('7d')['card_id_numeric'].nunique()
    df['unique_cards_per_ca_7d'] = res2.reset_index(level=0, drop=True)
    df = df.drop(columns=['card_id_numeric'])

    # 3
    print("\nunique_countries_24h")
    df['country_numeric'] = pd.factorize(df['ip_country'])[0]
    res4 = df.groupby('customer_account_id').rolling('24h')['country_numeric'].nunique()
    df['unique_countries_24h'] = res4.reset_index(level=0, drop=True)

    # 4
    print("\nunique_bin_countries_24h")
    df['bin_country_numeric'] = pd.factorize(df['card_country'])[0]
    res5 = df.groupby('customer_account_id').rolling('24h')['bin_country_numeric'].nunique()
    df['unique_bin_countries_24h'] = res5.reset_index(level=0, drop=True)

    df = df.drop(columns=['country_numeric', 'bin_country_numeric'])

    # 5
    print("\ntime_since_last_tx")
    df = df.sort_values(['customer_account_id', 'order_created_at'])
    df['time_since_last_tx'] = (
        df.groupby('customer_account_id')['order_created_at']
        .diff()
        .dt.total_seconds()
        .fillna(999999)
    )


    # повертаємо початковий хронологічний порядок
    df = df.sort_index().reset_index(drop=True)
    return df
