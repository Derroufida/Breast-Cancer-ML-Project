import os
import pandas as pd
import plotly.express as px
import streamlit as st

MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]   # both have a free tier

def contributions(model, X_new):
    """Exact effect of each feature for Logistic Regression: coefficient x scaled value."""
    z = model[:-1].transform(X_new)[0]
    return pd.DataFrame({"Feature": [c.replace("_", " ") for c in X_new.columns],
                         "Score": X_new.iloc[0].to_numpy(),
                         "Effect": model[-1].coef_[0] * z})

def ask_llm(table, label, proba, language):
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = (f"A logistic regression classified a breast cell sample as {label} "
              f"(estimated probability of malignant: {proba:.1%}). Scores go from 1 to 10. "
              "Positive effect pushes toward malignant, negative toward benign:\n"
              f"{table.to_string(index=False)}\n"
              f"Explain in {language}, in under 120 simple words, why the model decided this. "
              "Use only these numbers, add no medical advice, and say it is not a diagnosis.")
    for i, name in enumerate(MODELS):
        try:
            return client.models.generate_content(model=name, contents=prompt).text
        except Exception:
            if i == len(MODELS) - 1:
                raise

def show_explanation(model, X_new, language):
    proba = model.predict_proba(X_new)[0, 1]
    label = "Malignant" if model.predict(X_new)[0] == 1 else "Benign"
    t = contributions(model, X_new).sort_values("Effect")
    st.metric("Probability of malignant", f"{proba:.1%}")
    st.subheader("Why this result?")
    fig = px.bar(t, x="Effect", y="Feature", orientation="h",
                 color=t["Effect"] > 0, color_discrete_map={True: "#B4236B", False: "#12807A"})
    fig.update_layout(showlegend=False, yaxis={"categoryorder": "array", "categoryarray": t["Feature"]})
    st.plotly_chart(fig, width="stretch")
    st.caption("Pink pushes toward malignant, green toward benign (compared with the training average).")
    try:
        with st.spinner("Writing the explanation…"):
            st.info(ask_llm(t.round(2), label, proba, language))
    except Exception as e:
        top = t.sort_values("Effect", key=abs, ascending=False).head(3)
        st.warning(f"LLM explanation unavailable ({type(e).__name__}). "
                   f"Strongest factors: {', '.join(top['Feature'])}.")
