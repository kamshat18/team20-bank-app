"""
Team 20 (DreamTeam) - train and save the final model for the Streamlit app.

Same steps as our Week 2 / Week 3 notebooks:
  * duration is removed (target leakage)
  * was_contacted_before = 1 if pdays != -1
  * default / housing / loan -> 0/1
  * one-hot encoding (drop_first) for job, marital, education, contact, month, poutcome
  * StandardScaler on age, balance, day, campaign, pdays, previous (fitted on train only)
  * 80/20 stratified split, random_state=42
  * best model: KNN (k=5)

The difference: everything is put inside ONE scikit-learn Pipeline, so the app
can give the model raw inputs (e.g. job="student") and the pipeline does the
encoding and scaling by itself. This also fixes the small CV leak from Week 3.

Run:  python train_model.py      (needs bank-full.csv in the same folder)
"""
import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Binarizer, OneHotEncoder, StandardScaler

df = pd.read_csv("bank-full.csv", sep=";")

X = df.drop(columns=["y", "duration"])          # duration = target leakage
y = (df["y"] == "yes").astype(int)

scale_cols = ["age", "balance", "day", "campaign", "pdays", "previous"]
cat_cols = ["job", "marital", "education", "contact", "month", "poutcome",
            "default", "housing", "loan"]        # yes/no columns -> one 0/1 column each

preprocess = ColumnTransformer([
    ("scale", StandardScaler(), scale_cols),
    # was_contacted_before: pdays is -1 (never contacted) or >= 1, so "> -1" means "!= -1"
    ("was_contacted_before", Binarizer(threshold=-1), ["pdays"]),
    ("onehot", OneHotEncoder(drop="first", sparse_output=False), cat_cols),
])

model = Pipeline([
    ("preprocess", preprocess),
    ("knn", KNeighborsClassifier(n_neighbors=5)),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model.fit(X_train, y_train)
pred = model.predict(X_test)

n_features = model.named_steps["preprocess"].transform(X_test.head(1)).shape[1]
print("features after preprocessing:", n_features)
print("Test accuracy :", round(accuracy_score(y_test, pred), 3))
print("Test precision:", round(precision_score(y_test, pred), 3))
print("Test recall   :", round(recall_score(y_test, pred), 3))
print("Test F1       :", round(f1_score(y_test, pred), 3))

cv = cross_validate(model, X_train, y_train, cv=5, scoring=["accuracy", "f1"])
print(f"CV accuracy: {cv['test_accuracy'].mean():.3f} ± {cv['test_accuracy'].std():.3f}")
print(f"CV F1      : {cv['test_f1'].mean():.3f} ± {cv['test_f1'].std():.3f}")

joblib.dump(model, "model.joblib", compress=3)
print("saved model.joblib  (scikit-learn", sklearn.__version__, ")")
