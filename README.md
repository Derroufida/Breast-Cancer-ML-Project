# Breast Cancer Classification with Explainable AI

🔗 **Live demo:** [Open the app]([https://xxxx.streamlit.app](https://breast-cancer-ml-project-phv5swxbhmche8dshes7fz.streamlit.app/)
Predicts whether a breast cell sample is **benign** or **malignant** (Wisconsin Original dataset), with a Streamlit interface and an explanation written by an LLM (Gemini).

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

For the LLM explanation, set the `GEMINI_API_KEY` environment variable. Never commit the key.

## Files

- [`app.py`](app.py): interface and model
- [`explain.py`](explain.py): feature effects and LLM explanation
- [`Breast_Cancer_Mini_Project.ipynb`](Breast_Cancer_Mini_Project.ipynb): data cleaning, EDA and model comparison
- [`BREAST_CANCER_REPORT.pdf`](BREAST_CANCER_REPORT.pdf): project report

> Educational project, not a medical diagnostic tool.
