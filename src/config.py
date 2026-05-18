# цільова змінна
# TARGET = 'is_success'
TARGET = 'antifraud_applied'

NUM_FEATURES = [
    'tx_count_24h',
    'unique_cards_per_ca_7d',
    'unique_countries_24h',
    'unique_bin_countries_24h',
    'time_since_last_tx',
    'cascade_number',
    'amount',
    'card_exp_relative_scaled',
    'tx_hour',
    'tx_dayofweek',
    'customer_historical_tx_count',
    'is_new_customer'

]

CAT_FEATURES = [
    'is_country_match',
    'is_bot_suspicious',
    'shop_id',
    'transaction_type',
    'merchant_token_type',
    'settle_interval',
    'is_subscription',
    'platform',
    'is_secured',
    'token_type',
    'currency',
    'ip_country',
    'state',
    'city',
    'device',
    'psp_id',
    'acquiring_bank_id',
    'mcc_id',
    'is_payfac',
    'cardbrand',
    'cardtype',
    'bank',
    'card_country',
    'card_pan_type',
    'payment_source',
]

DROP_FEATURES = [
    'customer_account_id',
    'psp_order_id',
    'order_id' ,
    'order_created_at',
    'traffic_source',
    'antifraud_decision',
    'customer_first_name',
    'customer_last_name',
    'zip_code',
    'user_agent',
    'country_of_registation',
    'descriptor',
    'card_holder',
    'error_code',
    'amount_scaled',  # це масштабована сума, а CatBoost не потребує масштабування
    'is_success'

]

FEATURES = NUM_FEATURES + CAT_FEATURES