# Exoplanet Hunter AI 🪐

A machine learning project built on NASA's Kepler dataset to separate real exoplanets from false star signals and rank unconfirmed planet candidates.

![Dashboard](assets/dashboard_preview.png)

## About the Project
Most dips in starlight recorded by space telescopes turn out to be eclipsing binary stars or sensor noise rather than actual planets. After reading through Kepler transit papers and exoplanet habitability studies, I engineered physics-based features—like transit duty cycle, depth consistency, Earth Similarity Index (ESI), and Hycean ocean-world temperature/size bounds—instead of relying only on raw catalog numbers.

The model uses a 3-algorithm Voting Classifier (Random Forest, Extra Trees, and Gradient Boosting) trained on 7,316 verified Kepler stars (~98.8% 5-fold CV accuracy) and scans 2,248 unconfirmed candidates.

![Feature Importance](assets/feature_importance.png)

## Project Files
- `app.py` — Streamlit dashboard with top 5 candidate dossiers, Earth-distance scale diagrams, and a custom transit simulator.
- `notebooks/Exoplanet_hunter.ipynb` — Data cleaning, feature engineering, plots, and model training.
- `models/exoplanet_hunter_ensemble.joblib` — Trained ensemble model.
- `data/ai_discovered_exoplanets.csv` — Ranked unconfirmed exoplanet candidates.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
