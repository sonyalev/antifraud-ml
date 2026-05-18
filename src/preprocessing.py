import pandas as pd
from src.config import CAT_FEATURES, NUM_FEATURES


def preprocess_data(df):
    """
    Підготовка даних:
    заповнення пропусків - заповнюємо пусті значення мітками і сторюємо нові стовпці, тобто нормалізуємо існуючі
    типізація - ML-моделі (особливо CatBoost) потребують щоб категорії були чітко визначені
    та створення базових ознак is_country_match

    ми не скрізь заповнюємо пусті значення, а лише та де
    1. ці поля будуть використовуватись в антифрод-правилах (error_code)
    2. відсутність може бути реальним показником шахрайства, от наприклад user_agent щахраї часто підробляють або приховують

     antifraud_applied - створюємо цільову змінну, на основі того, що код помилки починається з 4, це тоді коли застосовується антифрод
    """

    df['customer_account_id'] = df['customer_account_id'].fillna('unknown_cust')

    for col in CAT_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown').astype(str)

    for col in NUM_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    if 'ip_country' in df.columns and 'card_country' in df.columns:
        df['is_country_match'] = (df['ip_country'] == df['card_country']).astype(int)
    else:
        df['is_country_match'] = 0

    if 'user_agent' in df.columns:
        df['user_agent'] = df['user_agent'].replace('<null>', 'empty_ua').fillna('empty_ua')
        df['is_bot_suspicious'] = (df['user_agent'] == 'empty_ua').astype(int)


    if 'error_code' in df.columns:
        df['error_code'] = df['error_code'].fillna('no_error').astype(str)
        df['has_error'] = (df['error_code'] != 'no_error').astype(int)

    df['antifraud_applied'] = df['error_code'].astype(str).str.startswith('4')
    df['antifraud_applied'] = df['antifraud_applied'].astype(int)

    #нові часові ознаки
    df['order_created_at'] = pd.to_datetime(df['order_created_at'], errors='coerce')
    #година доби (від 0 до 23)
    df['tx_hour'] = df['order_created_at'].dt.hour

    #день тижня
    df['tx_dayofweek'] = df['order_created_at'].dt.dayofweek

    df['customer_historical_tx_count'] = df.groupby('customer_account_id').cumcount()
    df['is_new_customer'] = (df['customer_historical_tx_count'] == 0).astype(int)


    return df