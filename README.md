# Anti-Fraud System

В основі роботи антифрод-системи лежить гібридний підхід, який поєднує:

1. антифрод-правила 
2. ризик оцінку на основі моделі CatBoost 


###  Структура антифрод-системи
![Структура антифрод-системи](images/Структура антифрод-системи.png)

### Схема процесу навчання моделі
<img src="images/Схема процесу навчання моделі.png" alt="Схема процесу навчання моделі" width="200">

### Схема імітації потоку транзакцій 
<img src="images/Схема імітації потоку транзакцій.png" alt="Схема імітації потоку транзакцій" width="200">

## Опис розроблених алгоритмів
###  Розрахунок динамічних ознак


<table style="width: 100%; table-layout: fixed;">
  <thead>
    <tr>
      <th width="15%">Ознака</th>
      <th width="55%">Опис</th>
      <th width="20%">Групування за полем</th>
      <th width="10%">Період</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>tx_count_24h</b></td>
      <td>Обчислює сумарну кількість транзакцій шляхом групування за унікальним ID клієнта за останні 24 години.</td>
      <td><code style="word-break: break-all;">customer_account_id</code></td>
      <td>останні 24 години</td>
    </tr>
    <tr>
      <td><b>unique_cards_per_ca_7d</b></td>
      <td>Обчислює кількість унікальних id банківських карток card_id шляхом групування за унікальним ID клієнта за останні 7 днів.</td>
      <td><code style="word-break: break-all;">customer_account_id</code></td>
      <td>останні 7 днів</td>
    </tr>
    <tr>
      <td><b>unique_countries_24h</b></td>
      <td>Обчислює кількість унікальних країн IP-адрес ip_country шляхом групування за унікальним ID клієнта за останні 24 години.</td>
      <td><code style="word-break: break-all;">customer_account_id</code></td>
      <td>останні 24 години</td>
    </tr>
    <tr>
      <td><b>unique_bin_countries_24h</b></td>
      <td>Обчислює кількість унікальних країн випуску банківських карт card_country шляхом групування за унікальним ID клієнта за останні 24 години.</td>
      <td><code style="word-break: break-all;">customer_account_id</code></td>
      <td>останні 24 години</td>
    </tr>
    <tr>
      <td><b>time_since_last_tx</b></td>
      <td>Обчислює різницю часу в секундах між поточним та попереднім платежем користувача шляхом групування за унікальним ID клієнта та сортування за хронологією. <br><i>*Якщо користувач вперше здійснює транзакцію, то встановлюється значення 999999.0.</i></td>
      <td><code style="word-break: break-all;">customer_account_id</code></td>
      <td>від попередньої транзакції</td>
    </tr>
  </tbody>
</table>