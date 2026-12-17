# Term Deposit Predictor — Team 20 (DreamTeam)

Streamlit-приложение для финального экзамена Introduction to Machine Learning.
Модель: **KNN (k = 5)**, лучшая модель из Week 3 (Test F1 = 0.290, Recall = 0.197).

## Файлы

| Файл | Зачем |
|---|---|
| `app.py` | Само приложение (заголовок, описание, поля ввода, кнопка Predict) |
| `model.joblib` | Сохранённая модель (Pipeline: scaler + one-hot + KNN). Приложение её только загружает, не переобучает |
| `.streamlit/config.toml` | Цвета темы (фиолетовые слайдеры и переключатели). Необязательно: без него дизайн тоже работает |
| `requirements.txt` | Библиотеки с теми же версиями, на которых обучена модель (scikit-learn 1.9.1) |
| `train_model.py` | Скрипт, который обучил и сохранил модель (нужен `bank-full.csv` рядом). Для деплоя не обязателен, но полезен на вопросах |
| `DEMO_SCRIPT.md` | Сценарий 3-минутного демо + ответы на вопросы |

## Деплой (≈10 минут)

1. **GitHub** → New repository → имя, например, `team20-bank-app` → **Public** → Create.
2. В репозитории: **Add file → Upload files** → перетащите `app.py`, `model.joblib`,
   `requirements.txt`, `train_model.py`, `README.md` → **Commit changes**.
   Все файлы должны лежать в корне репозитория, не в подпапке.
   Папку `.streamlit` проще создать отдельно: **Add file → Create new file**, в имени файла наберите
   `.streamlit/config.toml` (слеш сам создаст папку), вставьте содержимое из архива → Commit.
3. Зайдите на **share.streamlit.io** → Sign in with GitHub → **Create app** →
   «Deploy a public app from GitHub».
4. Repository: `ваш-логин/team20-bank-app`, Branch: `main`, Main file path: `app.py`.
5. **Advanced settings → Python version: 3.13** (модель обучалась на 3.13).
   Если 3.13 нет в списке, выберите 3.12.
6. App URL: можно задать понятный адрес, например `team20-bank`. Нажмите **Deploy**.
   Первая сборка занимает 2–5 минут.
7. Откройте ссылку **на телефоне**, нажмите «Likely YES» → Predict. Если всё работает,
   отправьте ссылку в задание.

**Если сборка упала на установке библиотек:** откройте `requirements.txt` на GitHub
(значок карандаша), уберите версии у `numpy` и `pandas` (оставьте просто `numpy`, `pandas`),
но **оставьте `scikit-learn==1.9.1`** — это должна быть та же версия, на которой сохранена модель.

## Запасной вариант на ноутбуке (обязателен по правилам)

```bash
pip install -r requirements.txt
streamlit run app.py
```
Откроется http://localhost:8501. Проверьте это сегодня, а в день экзамена держите терминал готовым.

## В день экзамена (19.12, 17:00, ауд. 367)

* Откройте ссылку за **15–30 минут** до демо: бесплатное приложение засыпает.
  Если видите «This app has gone to sleep», нажмите «Yes, get this app back up!» и подождите ~1 минуту.
* Держите открытыми две вкладки: онлайн-приложение и `localhost:8501` (запасной вариант).
