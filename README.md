# Airbnb Listing Recommender

Ranks Airbnb listings for guests with an XGBoost model trained on listing and guest features.

**Status:** Working prototype | **Stack:** Python, XGBoost, Streamlit | **Run:** `streamlit run app.py`

[What It Does](#what-it-does) · [Quickstart](#quickstart) · [Project Structure](#project-structure)

## What It Does

* **Synthetic data:** Generates listings, guest profiles, and interactions in `src/data_generator.py` so the pipeline runs without private booking data.
* **Feature engineering:** Builds listing, guest, interaction, and compatibility features in `src/feature_engineering.py`, covering price, review score, trip type, city match, and capacity fit.
* **Ranking model:** Trains an XGBoost classifier in `src/model.py` and ranks listings for a guest with the trained model.
* **Experiment checks:** Simulates A/B tests and sample size needs in `src/ab_testing.py` with a two proportion z test.
* **Interfaces:** Ships a Streamlit app in `app.py` and a Gradio app in `app_gradio.py` over the same modules.

All data in this repo is generated, so model scores and experiment results from a local run describe the synthetic data only. They are not measurements from live Airbnb traffic, and no conversion or revenue result is claimed here.

## Quickstart

```bash
pip install -r requirements.txt
streamlit run app.py
```

Use `python app_gradio.py` for the Gradio interface instead. Deployment notes for both interfaces sit in the markdown files at the repo root.

## Project Structure

```text
app.py                      Streamlit interface
app_gradio.py               Gradio interface
config.py                   Paths and model settings
src/data_generator.py       Synthetic listings, guests, and interactions
src/feature_engineering.py  Listing, guest, and compatibility features
src/model.py                XGBoost ranker training and scoring
src/ab_testing.py           Experiment simulation and analysis
requirements.txt            Python dependencies
```

Built by Aravind Kumar. More systems at github.com/stack-overflow-survivor

Part of a public AI engineering portfolio covering serving, agents, retrieval, and evaluation.
