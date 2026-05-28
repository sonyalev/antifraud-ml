import pandas as pd
import uuid
import random


def generate_card_ids(df):

    df = df.copy()     # копіюємо датасет
    unique_customers = df['customer_account_id'].unique()
    customer_to_cards = {}

    for cid in unique_customers:
        # скільки карток буде у цього клієнта
        # 73% - 1 карта, 20% - 2 карти, 5% - 3 карти, 2% - 4 карти, 1% - 5 карт
        num_cards = random.choices([1, 2, 3, 4, 5], weights=[73, 20, 5, 2, 1])[0]

        cards = [f"{uuid.uuid4().hex[:36]}" for _ in range(num_cards)]
        customer_to_cards[cid] = cards

    # сторюємо нову колонку
    df['card_id'] = df['customer_account_id'].apply(lambda x: random.choice(customer_to_cards[x]))

    return df
