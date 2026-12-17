"""
Team 20 (DreamTeam) - Term Deposit Predictor
Streamlit app for the Introduction to Machine Learning final exam.

Run locally:  streamlit run app.py
The app only LOADS the saved model (model.joblib). It never retrains it.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Term Deposit Predictor · Team 20", layout="centered")


# ---------- 1. Load the saved model (once, then cached) ----------
@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "model.joblib")


model = load_model()

# ---------- 2. Style ----------
st.markdown(
    """
<style>

:root{
  --ink:#0F172A; --muted:#64748B; --violet:#5B3DF5; --violet2:#8B5CF6;
  --coral:#FF6B4A; --yes:#10B981; --no:#F43F5E; --card:#FFFFFF; --line:#E6E8F2;
}
html, body, body *:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded) {
  font-family:"Times New Roman", Times, serif !important;
}
h1, h2, h3, h4, .hero-title, .verdict { letter-spacing:0; }

.stApp {
  background:
    radial-gradient(900px 500px at 100% -10%, rgba(139,92,246,.16), transparent 60%),
    radial-gradient(700px 400px at -10% 30%, rgba(255,107,74,.10), transparent 60%),
    #F5F6FB;
}
.block-container { padding-top:2.2rem; max-width:860px; }
header[data-testid="stHeader"] { background:transparent; }

/* ---------- hero ---------- */
.hero{
  position:relative; overflow:hidden; border-radius:28px; padding:34px 34px 28px;
  background:linear-gradient(135deg,#0B1240 0%,#2A1B8F 55%,#5B3DF5 100%);
  color:#fff; box-shadow:0 24px 60px -24px rgba(43,27,143,.55); margin-bottom:22px;
}
.hero:before, .hero:after{
  content:""; position:absolute; border-radius:50%; filter:blur(2px); opacity:.55;
}
.hero:before{ width:260px; height:260px; right:-60px; top:-80px;
  background:radial-gradient(circle at 30% 30%, #FF8A65, #FF6B4A 45%, transparent 70%); animation:float 9s ease-in-out infinite; }
.hero:after{ width:180px; height:180px; right:140px; bottom:-90px;
  background:radial-gradient(circle at 30% 30%, #A78BFA, #8B5CF6 45%, transparent 70%); animation:float 11s ease-in-out infinite reverse; }
@keyframes float{ 0%,100%{transform:translateY(0)} 50%{transform:translateY(14px)} }
.hero-badge{ display:inline-block; font-size:.78rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase;
  background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25); padding:6px 12px; border-radius:999px; }
.hero-title{ font-size:2.7rem; line-height:1.05; font-weight:700; margin:14px 0 10px; position:relative; z-index:1; }
.hero-title span{ background:linear-gradient(90deg,#FFB199,#FF6B4A); -webkit-background-clip:text; background-clip:text; color:transparent; }
.hero-sub{ font-size:1.02rem; color:rgba(255,255,255,.85); max-width:560px; position:relative; z-index:1; margin:0; }
.chips{ display:flex; flex-wrap:wrap; gap:10px; margin-top:20px; position:relative; z-index:1; }
.chip{ background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.2); border-radius:14px; padding:10px 14px; }
.chip b{ display:block;  font-size:1.25rem; }
.chip small{ color:rgba(255,255,255,.75); font-size:.78rem; }

/* ---------- section titles ---------- */
.step{ display:flex; align-items:center; gap:12px; margin:4px 0 6px; }
.step .num{ width:34px; height:34px; border-radius:11px; display:grid; place-items:center; color:#fff; font-weight:700;
   background:linear-gradient(135deg,var(--violet),var(--violet2));
  box-shadow:0 8px 18px -8px rgba(91,61,245,.8); }
.step .txt{  font-size:1.25rem; font-weight:600; color:var(--ink); }
.step .hint{ color:var(--muted); font-size:.86rem; margin-left:auto; }
.label-small{ color:var(--muted); font-size:.85rem; font-weight:600; letter-spacing:.06em; text-transform:uppercase; margin:6px 0 8px; }

/* ---------- cards (bordered containers) ---------- */
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .step){
  background:var(--card); border:1px solid var(--line) !important; border-radius:22px !important;
  box-shadow:0 10px 30px -18px rgba(15,23,42,.25); padding:22px 22px 18px;
}

/* ---------- buttons ---------- */
.stButton button{
  width:100%; border-radius:14px; font-weight:600; border:1px solid var(--line); background:#fff; color:var(--ink);
  transition:transform .15s ease, box-shadow .15s ease, border-color .15s ease; min-height:46px;
}
.stButton button:hover{ transform:translateY(-2px); border-color:var(--violet); color:var(--violet);
  box-shadow:0 10px 22px -12px rgba(91,61,245,.6); }
.stButton button[kind="primary"]{
  background:linear-gradient(90deg,#5B3DF5,#8B5CF6 50%,#FF6B4A); background-size:200% 100%;
  color:#fff; border:none; min-height:60px; font-size:1.15rem; letter-spacing:.01em;
  box-shadow:0 16px 30px -14px rgba(91,61,245,.8); animation:shine 6s ease infinite;
}
.stButton button[kind="primary"] p{ font-size:1.2rem !important; font-weight:700; color:#fff; }
.stButton button[kind="primary"]:hover{ color:#fff; transform:translateY(-2px) scale(1.01); }
@keyframes shine{ 0%,100%{background-position:0% 0} 50%{background-position:100% 0} }

/* ---------- result ---------- */
.result{ border-radius:26px; padding:28px; color:#fff; margin:8px 0 16px; position:relative; overflow:hidden;
  animation:pop .45s cubic-bezier(.2,1.4,.4,1); }
@keyframes pop{ from{transform:scale(.94); opacity:0} to{transform:scale(1); opacity:1} }
.result.yes{ background:linear-gradient(135deg,#047857,#10B981 60%,#6EE7B7); box-shadow:0 24px 50px -22px rgba(16,185,129,.8); }
.result.no{ background:linear-gradient(135deg,#9F1239,#F43F5E 60%,#FDA4AF); box-shadow:0 24px 50px -22px rgba(244,63,94,.8); }
.result .top{ display:flex; justify-content:space-between; align-items:flex-start; gap:16px; flex-wrap:wrap; }
.result .kicker{ text-transform:uppercase; letter-spacing:.1em; font-size:.78rem; font-weight:600; opacity:.85; }
.result .verdict{ font-size:2.3rem; font-weight:700; line-height:1.05; margin:6px 0 4px; }
.result .sub{ opacity:.92; font-size:1rem; }
.result .big{  font-size:3.4rem; font-weight:700; line-height:1; text-align:right; }
.result .big small{ display:block; font-size:.8rem; font-weight:500; opacity:.85; letter-spacing:.05em; text-transform:uppercase; }
.neigh{ display:flex; gap:10px; margin-top:20px; flex-wrap:wrap; }
.person{ width:58px; height:58px; border-radius:18px; display:grid; place-items:center; font-size:1.05rem; font-weight:700;
  background:rgba(255,255,255,.18); border:1px solid rgba(255,255,255,.35); animation:pop .4s both; }
.person.y{ background:#fff; color:#047857; }
.legend{ font-size:.85rem; opacity:.9; margin-top:10px; }

/* ---------- model bars ---------- */
.bars{ display:flex; flex-direction:column; gap:12px; margin:8px 0 6px; }
.bar-row{ display:grid; grid-template-columns:190px 1fr 52px; align-items:center; gap:12px; font-size:.92rem; }
.bar-track{ height:14px; border-radius:999px; background:#EEF0F7; overflow:hidden; }
.bar-fill{ height:100%; border-radius:999px; background:#CBD5E1; }
.bar-fill.best{ background:linear-gradient(90deg,#5B3DF5,#FF6B4A); }
.bar-row b{  }
.footer{ text-align:center; color:var(--muted); font-size:.85rem; margin:30px 0 10px; }
@media (max-width:640px){
  .hero{ padding:26px 22px; } .hero-title{ font-size:2rem; }
  .result .verdict{ font-size:1.8rem; } .result .big{ font-size:2.6rem; text-align:left; }
  .person{ width:46px; height:46px; font-size:.95rem; border-radius:14px; }
  .bar-row{ grid-template-columns:120px 1fr 44px; font-size:.82rem; }
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------- 3. Options (same values as in bank-full.csv) ----------
JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed", "unknown"]
MARITAL = ["married", "single", "divorced"]
EDUCATION = ["primary", "secondary", "tertiary", "unknown"]
CONTACT = ["cellular", "telephone", "unknown"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
POUTCOME = ["success", "failure", "other", "unknown"]

# Real clients from our test set for the live demo
EXAMPLES = {
    "likely_yes": dict(age=64, job="retired", marital="divorced", education="primary",
                       default="no", balance=109, housing="no", loan="no",
                       contact="cellular", day=23, month="jun", campaign=1,
                       contacted_before="Yes", pdays=225, previous=2, poutcome="success"),
    "likely_no": dict(age=40, job="blue-collar", marital="married", education="primary",
                      default="no", balance=640, housing="yes", loan="yes",
                      contact="unknown", day=8, month="may", campaign=2,
                      contacted_before="No", pdays=30, previous=1, poutcome="unknown"),
    "missed_buyer": dict(age=40, job="technician", marital="married", education="secondary",
                         default="no", balance=42, housing="no", loan="no",
                         contact="cellular", day=13, month="aug", campaign=2,
                         contacted_before="No", pdays=30, previous=1, poutcome="unknown"),
}
for key, value in EXAMPLES["likely_no"].items():
    st.session_state.setdefault(key, value)


def load_example(name):
    for key, value in EXAMPLES[name].items():
        st.session_state[key] = value
    st.session_state.pop("result", None)


def step(num, text, hint=""):
    st.markdown(f'<div class="step"><div class="num">{num}</div><div class="txt">{text}</div>'
                f'<div class="hint">{hint}</div></div>', unsafe_allow_html=True)


# ---------- 4. Hero: title + description ----------
st.markdown(
    """
<div class="hero">
  <div class="hero-badge">Team 20 · DreamTeam</div>
  <div class="hero-title">Will this client say <span>YES</span>?</div>
  <p class="hero-sub">This app predicts whether a bank client will <b>subscribe to a term deposit</b>
  after a marketing phone call. Fill in the client's details and press <b>Predict</b>.</p>
  <div class="chips">
    <div class="chip"><b>45,211</b><small>real bank clients</small></div>
    <div class="chip"><b>KNN · k = 5</b><small>our best model</small></div>
    <div class="chip"><b>F1 0.29</b><small>vs 0.28 baseline</small></div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown('<div class="label-small">Try a real client from our test set</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
c1.button("Likely YES", on_click=load_example, args=("likely_yes",), use_container_width=True)
c2.button("Likely NO", on_click=load_example, args=("likely_no",), use_container_width=True)
c3.button("Model mistake", on_click=load_example, args=("missed_buyer",), use_container_width=True,
          help="A real buyer who was never contacted before: the model misses them.")

# ---------- 5. Inputs ----------
with st.container(border=True):
    step(1, "About the client", "personal & money")
    a, b = st.columns(2)
    with a:
        st.number_input("Age", min_value=18, max_value=95, step=1, key="age")
        st.selectbox("Job", JOBS, key="job")
        st.selectbox("Marital status", MARITAL, key="marital")
        st.selectbox("Education", EDUCATION, key="education")
    with b:
        st.number_input("Average yearly balance (€)", min_value=-10000, max_value=110000,
                        step=100, key="balance", help="Can be negative (the client is in debt).")
        st.radio("Housing loan?", ["no", "yes"], horizontal=True, key="housing")
        st.radio("Personal loan?", ["no", "yes"], horizontal=True, key="loan")
        st.radio("Credit in default?", ["no", "yes"], horizontal=True, key="default")

with st.container(border=True):
    step(2, "This campaign", "the last call")
    a, b = st.columns(2)
    with a:
        st.selectbox("Contact type", CONTACT, key="contact")
        st.selectbox("Month of the last call", MONTHS, key="month")
    with b:
        st.slider("Day of the month", 1, 31, key="day")
        st.number_input("Calls in this campaign", min_value=1, max_value=63, step=1, key="campaign")

with st.container(border=True):
    step(3, "Previous campaign", "history")
    st.radio("Was the client contacted in a previous campaign?", ["No", "Yes"],
             horizontal=True, key="contacted_before")
    if st.session_state["contacted_before"] == "Yes":
        a, b, c = st.columns(3)
        a.selectbox("Previous result", POUTCOME, key="poutcome")
        b.number_input("Days since last contact", min_value=1, max_value=871, step=1, key="pdays")
        c.number_input("Previous contacts", min_value=1, max_value=275, step=1, key="previous")
    else:
        st.caption("Never contacted before → days since last contact = −1, previous contacts = 0, "
                   "previous result = unknown (same coding as the dataset).")


def build_input():
    s = st.session_state
    never = s["contacted_before"] == "No"
    row = {
        "age": s["age"], "job": s["job"], "marital": s["marital"],
        "education": s["education"], "default": s["default"], "balance": s["balance"],
        "housing": s["housing"], "loan": s["loan"], "contact": s["contact"],
        "day": s["day"], "month": s["month"], "campaign": s["campaign"],
        "pdays": -1 if never else s["pdays"],
        "previous": 0 if never else s["previous"],
        "poutcome": "unknown" if never else s["poutcome"],
    }
    return pd.DataFrame([row])


# ---------- 6. Predict button + result ----------
st.write("")
celebrate = False
if st.button("Predict", type="primary", use_container_width=True):
    X = build_input()
    pred = int(model.predict(X)[0])
    proba_yes = float(model.predict_proba(X)[0, 1])
    st.session_state["result"] = (pred, proba_yes, X)
    celebrate = pred == 1

if "result" in st.session_state:
    pred, proba_yes, X = st.session_state["result"]
    n_yes = round(proba_yes * 5)
    people = "".join(
        f'<div class="person {"y" if i < n_yes else ""}" style="animation-delay:{i * 0.08:.2f}s">'
        f'{"Yes" if i < n_yes else "No"}</div>'
        for i in range(5)
    )
    if pred == 1:
        cls, verdict, sub = "yes", "YES — likely to subscribe", "Call this client first!"
    else:
        cls, verdict, sub = "no", "NO — unlikely to subscribe", "Probably not worth calling first."
    st.markdown(
        f"""
<div class="result {cls}">
  <div class="top">
    <div>
      <div class="kicker">Prediction</div>
      <div class="verdict">{verdict}</div>
      <div class="sub">{sub}</div>
    </div>
    <div class="big">{proba_yes:.0%}<small>chance of “yes”</small></div>
  </div>
  <div class="neigh">{people}</div>
  <div class="legend"><b>{n_yes} of the 5 most similar clients</b> in our training data subscribed.
  The model says YES when at least 3 of 5 did.</div>
</div>
""",
        unsafe_allow_html=True,
    )
    if celebrate:
        st.balloons()
    with st.expander("Input sent to the model"):
        st.dataframe(X, hide_index=True)

# ---------- 7. About the model ----------
st.write("")
with st.container(border=True):
    step("i", "About the model", "how good is it?")
    t1, t2, t3 = st.tabs(["Results", "How it works", "Limitations"])
    with t1:
        st.markdown(
            """
<div class="label-small">F1-score for the “yes” class (test set, 9,043 clients)</div>
<div class="bars">
  <div class="bar-row"><span><b>KNN, k = 5 (this app)</b></span>
    <div class="bar-track"><div class="bar-fill best" style="width:97%"></div></div><b>0.290</b></div>
  <div class="bar-row"><span>Logistic Regression (baseline)</span>
    <div class="bar-track"><div class="bar-fill" style="width:93%"></div></div><b>0.280</b></div>
  <div class="bar-row"><span>Decision Tree, depth = 5</span>
    <div class="bar-track"><div class="bar-fill" style="width:82%"></div></div><b>0.247</b></div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.markdown(
            """
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.893 | 0.664 | 0.178 | 0.280 |
| **KNN, k = 5 (this app)** | **0.887** | **0.553** | **0.197** | **0.290** |
| Decision Tree, depth = 5 | 0.893 | 0.691 | 0.150 | 0.247 |

5-fold CV F1 of the app model: **0.289 ± 0.014**. Accuracy is not our main metric: only 11.7% of
clients said “yes”, so always answering “no” already gives 88% accuracy.
            """
        )
    with t2:
        st.markdown(
            """
1. **Data:** UCI Bank Marketing (`bank-full.csv`), 45,211 clients of a Portuguese bank.
   We removed `duration`: the call length is only known after the call (target leakage).
2. **Preprocessing:** StandardScaler on 6 numeric columns, one-hot encoding of the text columns,
   and a `was_contacted_before` flag.
3. **Model:** KNN finds the **5 most similar clients** from training and takes a majority vote.
4. Everything is saved as **one scikit-learn Pipeline** in `model.joblib`. The app only loads it
   (trained once on 36,168 clients, stratified 80/20 split, random_state = 42).
            """
        )
    with t3:
        st.markdown(
            """
- **Good at:** clients with a **successful previous campaign**, the strongest signal in all our models.
- **Weak at:** it finds only **about 1 in 5 buyers**. Clients who were never contacted before
  look the same whether they buy or not, so the model usually says “no” for them.
- **Next step:** class weights or a lower decision threshold to catch more buyers.
            """
        )

st.markdown('<div class="footer">Made by <b>Team 20 · DreamTeam</b> (Kamshat & Almas) · '
            'Introduction to Machine Learning · Final exam 2026</div>', unsafe_allow_html=True)
