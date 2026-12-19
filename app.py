from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from explain import show_explanation
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, precision_score, confusion_matrix

st.set_page_config(page_title="Breast Cancer Classifier", page_icon="🎗️", layout="wide")
PLUM, ROSE, TEAL = "#3D1F4E", "#B4236B", "#12807A"
COLORS = {"Benign": TEAL, "Malignant": ROSE}

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;700&display=swap');
h1,h2,h3 {{font-family:'Sora',sans-serif; color:{PLUM};}}
.hero {{background:{PLUM}; border-radius:22px; padding:34px 38px; border-bottom:8px solid {ROSE};}}
.hero h1 {{color:#fff; margin:0; padding:0;}} .hero p {{color:#EBD9E8; margin:10px 0 0; font-size:1.1rem;}}
[data-testid="stMetric"] {{background:#fff; border:1px solid #E7D6E4; border-radius:14px; padding:14px 18px;}}
.result {{border-radius:18px; padding:26px; color:#fff; text-align:center; font-size:1.7rem; font-weight:700;}}
</style>""", unsafe_allow_html=True)

COLS = ["Sample_code_number", "Clump_Thickness", "Uniformity_Cell_Size", "Uniformity_Cell_Shape",
        "Marginal_Adhesion", "Single_Epithelial_Cell_Size", "Bare_Nuclei", "Bland_Chromatin",
        "Normal_Nucleoli", "Mitoses", "Class"]
FEATURES = COLS[1:-1]
label = lambda c: c.replace("_", " ")

@st.cache_data
def load_data():
    raw = pd.read_csv(Path(__file__).parent / "breast-cancer-wisconsin.data",
                      header=None, names=COLS, na_values="?")
    df = raw.drop_duplicates().copy()
    df["Diagnosis"] = df["Class"].map({2: "Benign", 4: "Malignant"})
    return raw, df

def pipe(model):
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()), ("model", model)])

@st.cache_resource(show_spinner="Training the model…")
def train():
    _, df = load_data()
    X, y = df[FEATURES], (df["Class"] == 4).astype(int)
    # Same split as the notebook (-1 = test)
    fold = pd.read_csv(Path(__file__).parent / "split.csv")["fold"].to_numpy()
    tr, te = fold != -1, fold == -1
    best = pipe(LogisticRegression(random_state=42, max_iter=1000)).fit(X[tr], y[tr])
    return best, y[te], best.predict(X[te])

raw, df = load_data()
model, y_test, y_pred = train()
# Cross-validation results reported in the notebook
scores = pd.DataFrame(
    {"Accuracy": [.9587, .9353, .9551], "Precision": [.9416, .9152, .9305],
     "Recall": [.9360, .8874, .9358], "F1": [.9383, .9008, .9331]},
    index=["Logistic Regression", "Decision Tree", "Random Forest"])

st.markdown('<div class="hero"><h1>🎗️ Breast Cancer Classifier</h1>'
            '<p>From raw cell measurements to a benign or malignant prediction. '
            'Wisconsin (Original) dataset.</p></div>', unsafe_allow_html=True)
st.write("")
overview, cleaning, eda, compare, predict = st.tabs(
    ["Overview", "Data cleaning", "Exploration", "Models", "Prediction"])

with overview:
    a, b, c, d = st.columns(4)
    a.metric("Records after cleaning", len(df))
    b.metric("Features", len(FEATURES))
    c.metric("Test accuracy", f"{accuracy_score(y_test, y_pred):.1%}")
    d.metric("Malignant recall (test)", f"{recall_score(y_test, y_pred):.1%}")
    left, right = st.columns([1, 1])
    left.subheader("Objective")
    left.write("Classify a tumour as benign or malignant from nine cytological scores (1 to 10). "
               "Steps: load the data, clean it, explore it, compare three models and evaluate Logistic Regression.")
    left.info("Educational project. It is not a medical diagnostic tool.")
    fig = px.pie(df, names="Diagnosis", color="Diagnosis", color_discrete_map=COLORS, hole=.6)
    right.plotly_chart(fig, width="stretch")

with cleaning:
    a, b, c = st.columns(3)
    a.metric("Exact duplicates removed", len(raw) - len(df))
    b.metric("Missing Bare Nuclei", int(df["Bare_Nuclei"].isna().sum()))
    nclass = df.groupby("Sample_code_number")["Class"].nunique()
    c.metric("IDs with conflicting labels", int((nclass > 1).sum()))
    st.table(pd.DataFrame({
        "Problem": ["Exact duplicate rows", "Missing values", "Repeated sample IDs", "Conflicting labels"],
        "Decision": ["Removed", "Median imputation inside the pipeline",
                     "Kept; each ID stays in only train or test", "Kept and reported as a limitation"]}))
    st.dataframe(df.head(20), width="stretch", hide_index=True)

with eda:
    f = st.selectbox("Feature", FEATURES, format_func=label)
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(df, x=f, color="Diagnosis", barmode="group",
                                color_discrete_map=COLORS, labels={f: label(f)}), width="stretch")
    b.plotly_chart(px.box(df, x="Diagnosis", y=f, color="Diagnosis",
                          color_discrete_map=COLORS, labels={f: label(f)}), width="stretch")
    st.subheader("Correlation between features and class")
    corr = df[FEATURES + ["Class"]].corr().round(2)
    st.plotly_chart(px.imshow(corr, text_auto=True, zmin=-1, zmax=1, height=650,
                              color_continuous_scale=[TEAL, "#FFFFFF", ROSE]), width="stretch")

with compare:
    st.subheader("5-fold cross-validation (notebook results)")
    st.dataframe(scores.style.format("{:.1%}").highlight_max(color="#F3CFE1"), width="stretch")
    st.write("Logistic Regression was selected: highest accuracy and F1-score. Its recall is "
             "almost identical to Random Forest, and it is simpler to interpret.")
    a, b = st.columns(2)
    cm = confusion_matrix(y_test, y_pred)
    a.subheader("Logistic Regression on the test set")
    a.plotly_chart(px.imshow(cm, text_auto=True, x=["Benign", "Malignant"], y=["Benign", "Malignant"],
                   labels={"x": "Predicted", "y": "Actual"},
                   color_continuous_scale=["#FFFFFF", ROSE]), width="stretch")
    b.subheader("Test results")
    b.metric("Precision (malignant)", f"{precision_score(y_test, y_pred):.1%}")
    b.metric("Test records", len(y_test))

with predict:
    st.subheader("Enter the nine scores")
    cols = st.columns(3)
    values = {f: cols[i % 3].slider(label(f), 1, 10, 1) for i, f in enumerate(FEATURES)}
    language = st.selectbox("Explanation language", ["Arabic", "French", "English"])
    if st.button("Predict", type="primary", width="stretch"):
        X_new = pd.DataFrame([values])
        bad = model.predict(X_new)[0] == 1
        st.markdown(f'<div class="result" style="background:{ROSE if bad else TEAL}">'
                    f'{"Malignant" if bad else "Benign"}</div>', unsafe_allow_html=True)
        st.caption("Model output for educational use only. A doctor makes the diagnosis.")
        show_explanation(model, X_new, language)
