# 3-minute live demo — Team 20 (Kamshat & Almas)

Каждый говорит примерно поровну. Текст на английском — это то, что произносится;
в квадратных скобках — что нажимать.

---

## 0:00–0:30 · The problem — **Almas**

"A Portuguese bank calls thousands of clients to offer a term deposit, but only about
12% say yes, so most calls are wasted. Our app predicts, **before the call**, whether a client
is likely to subscribe, so the call team can call the most promising clients first.
We trained it on the UCI Bank Marketing dataset: 45,211 real clients."

## 0:30–1:00 · The model — **Almas**

"Our best model is **K-Nearest Neighbours with k = 5**. For a new client, it finds the 5 most
similar past clients and looks at what they did. Because only 12% said yes, accuracy is
misleading: saying 'no' to everyone already gives 88%. So we use F1 and recall for the 'yes' class.
KNN got **F1 = 0.29**, better than our Logistic Regression baseline at 0.28,
and it finds about **20 of every 100 real buyers**."

## 1:00–2:00 · Live demo — **Kamshat**

[Открыть ссылку в браузере]

"This is our app. It loads our saved model file — it does not retrain anything."

**Example 1** — [нажать **Likely YES** → **Predict**]
"This is a real client from our test set: 64 years old, retired, and the **previous campaign
was a success**. Prediction: **YES**: all 5 of the most similar clients subscribed.
Notice the balance is only 109 euros, and the model still says yes. That matches what we found:
past success matters a lot, balance barely matters."

**Example 2** — [нажать **Likely NO** → **Predict**]
"Second client: 40, blue-collar, has a housing loan and a personal loan, and was **never contacted
before**. Prediction: **NO**: none of the 5 similar clients subscribed."

(Если есть время, сразу после Example 1 поменять одно поле вживую: **balance 109 → 2000**
и снова нажать Predict. Результат так и останется YES, 5 из 5. Это показывает, что баланс почти не влияет.
Проверено заранее.)

## 2:00–3:00 · Wrap-up — **Kamshat**, then **Almas**

**Kamshat** — what it does well:
"The model is good at spotting clients with a successful past campaign. They are the strongest
signal in all our models."

**Almas** — one limitation: [нажать **Model mistake** → **Predict**]
"This client really subscribed, but the model says NO. The client was never contacted before, and for
such clients buyers and non-buyers look the same, so all 5 neighbours are 'no'.
Overall the model misses about 80% of buyers. Next steps: class weights or a lower decision
threshold to catch more of them."

---

## Возможные вопросы (может ответить любой)

| Вопрос | Короткий ответ |
|---|---|
| How does KNN make a prediction? | It scales the inputs, finds the 5 closest training clients by distance and takes the majority vote. 3 or more “yes” → YES. The percentage in the app = share of the 5 neighbours who said yes. |
| Why k = 5? | We tried a few values by hand; 5 gave the best F1 without overfitting (CV F1 0.289 ± 0.014 ≈ test F1 0.290). |
| Why is there no “call duration” input? | Duration is only known after the call ends, so using it would be target leakage. We removed it. |
| How does the app get from “job = student” to numbers? | The saved file is a scikit-learn **Pipeline**: one-hot encoding for text columns, StandardScaler for 6 numeric columns, a was_contacted_before flag, then KNN. The app passes raw values; the pipeline does the rest. |
| Does the app retrain the model? | No. `train_model.py` trained it once and saved `model.joblib`; `app.py` only does `joblib.load` (cached with `st.cache_resource`). |
| Why not accuracy? | 88% of clients say no; a model that always says no gets 88% accuracy but finds zero buyers. |
| What is “contacted before = No”? | Same coding as the dataset: pdays = −1, previous = 0, poutcome = unknown. |
| Why is the KNN F1 only 0.29? | The classes are very unbalanced and we used the default 0.5 threshold with no class weights. Our honest limitation. |
| Your hypothesis? | Half right: poutcome = success is the top feature (LR coef +2.27, 61.6% of tree importance), but balance has almost no importance (0.010). |
| What changed from Week 3? | Same model and same test scores. We wrapped preprocessing + KNN in one Pipeline, which also fixes the small CV leak we reported. |
| I typed a huge balance (e.g. 10,000+) and the answer changed — why? | Very large balances are rare (outliers we saw in EDA). KNN looks at distances, so a far-away value pulls in neighbours from a different group of clients. Distance-based models are sensitive to outliers; a tree-based model would handle this better. |
| How did you deploy it? | app.py + model.joblib + requirements.txt in a public GitHub repo, deployed on Streamlit Community Cloud. Same scikit-learn version as training (1.9.1). |

Если экзаменатор вводит свои значения: просто меняйте поля и жмите **Predict**.
Ничего не может сломаться: у всех полей ограничены диапазоны, а выпадающие списки содержат только значения из датасета.
