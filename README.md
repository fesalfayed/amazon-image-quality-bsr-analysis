# Amazon Image Quality and Sales Rank Modeling

Can product-image quality metrics help predict Amazon Best Seller Rank when
combined with price, ratings, and review features?

## Summary

- Built regression models for an Amazon sales-rank proxy using 17k+ product records.
- Added computer-vision image-quality features: clutter, background, color balance, edge density, and image count.
- Compared visual-only, visual+price, and full visual+price+review feature sets.
- Interpreted model behavior with feature importance and SHAP-style analysis.
- Packaged the final model behind FastAPI plus a Streamlit demo interface.

## Result

| model | features | R² on log-BSR | MAE (ranks) | improvement |
| :--- | :--- | ---: | ---: | :--- |
| Image-only | 11 visual metrics | 0.0823 | 2,708 | baseline |
| Image + price | visual metrics + pricing | 0.0956 | 2,543 | +16.2% R² |
| Full model | visual + price + review/sentiment features | 0.1124 | 2,381 | +36.6% R² |

The honest takeaway: image quality is predictive, but not sufficient by itself.
The strongest model still explains only part of the variance, which matches the
market reality that category dynamics, brand, pricing, reviews, and seasonality
matter heavily.

## Research question

Can visual product-listing quality improve BSR prediction once the model also
sees marketplace features like price and review distribution?

This is predictive analysis, not causal inference. The dataset is observational,
so the model can identify useful associations but cannot prove that changing an
image alone will cause better sales rank.

## Dataset

- 17k+ Amazon product records from 2024–2025.
- Product metadata, pricing, sales-rank proxy fields, and review breakdowns.
- Computer-vision image metrics computed from product images.

## Features

| group | examples |
| :--- | :--- |
| Visual quality | `image_count`, `edge_density`, `bg_white_pct`, `bg_neutral_pct`, `clutter_score` |
| Color/composition | `n_clusters_sig`, `color_entropy`, `largest_cluster_pct`, `color_balance` |
| Price/sales | `sd_price`, `sd_list_price`, `price_discount_pct`, `sd_number_bought_past_month` |
| Reviews | `sd_rating_pct_1` … `sd_rating_pct_5`, sentiment-derived features |

## Technical approach

1. Cleaned and enriched marketplace records.
2. Log-transformed BSR to reduce extreme skew.
3. Built stratified train/test splits with quantile bins.
4. Trained XGBoost regressors with randomized hyperparameter search.
5. Compared feature groups to quantify marginal signal from image, price, and review features.
6. Serialized the final model and exposed it through FastAPI + Streamlit.

## Repository layout

```text
notebooks/
  01_data_collection_and_cleaning.ipynb
  02_exploratory_data_analysis.ipynb
  03_modeling_pipeline.ipynb
  04_data_enrichment_and_enhanced_modeling.ipynb
  05_train_deployment_model.ipynb
deployment/
  main.py          # FastAPI backend
  app.py           # Streamlit frontend
  model.pkl        # trained XGBoost model
  sample_batch.csv # batch prediction example
data/
  raw/
  processed/
src/
  data_collection.py
```

## Run the deployment demo

```bash
conda env create -f deployment/deployment_env.yml
conda activate amazon_deployment

cd deployment
uvicorn main:app --reload --port 8000
# in another terminal
streamlit run app.py
```

- FastAPI docs: http://localhost:8000/docs
- Streamlit UI: http://localhost:8501

## Limitations

- Observational data only; no causal claims.
- Cross-category model can hide category-specific effects.
- Static snapshot does not model seasonality or trend dynamics.
- Some marketplace signals were incomplete or missing.

## Next steps

- Train category-specific models.
- Add CNN/deep image embeddings alongside handcrafted image metrics.
- Collect longitudinal BSR data.
- Test image changes with controlled seller-side A/B experiments.
