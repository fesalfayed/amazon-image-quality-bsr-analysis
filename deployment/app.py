import streamlit as st
import requests
import pandas as pd


# Run the app:
    # 1-Open another terminal
    # 2-Activate env (run in terminal: conda activate amazon_deployment)
    # 3-Set your working directory to the deployment folder (run in terminal: cd deployment/)
    # 4-Execute app.py (run in terminal: streamlit run app.py)



API_BASE = "http://localhost:8000"

# Page configuration
st.set_page_config(
    page_title="Amazon BSR Predictor",
    page_icon="📦",
    layout="wide"
)

# Title and description
st.title("📦 Amazon Best Seller Rank Predictor")
st.markdown("""
**Team:** CAP_3764_2025_Fall_Team_1 | **Submission #3**

This application predicts Amazon Best Seller Rank (BSR) based on:
- Image quality metrics (clutter, edge density, background)
- Pricing information
- Review ratings

Lower BSR = Better sales performance (e.g., #1 is best-selling product)
""")

# Create tabs
tab_predict, tab_batch = st.tabs(
    ["🔮 Single Prediction", "📂 Batch Prediction"]
)

# -------------------------------------------------
# Tab 1: Single Prediction
# -------------------------------------------------
with tab_predict:
    st.subheader("Single Product Prediction")

    st.markdown("**Enter product features:**")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("##### Image Quality Metrics")
        image_count = st.number_input(
            "Number of Images",
            min_value=1.0,
            max_value=30.0,
            value=18.0,
            step=1.0,
            help="Total product images (1-30)"
        )

        clutter_score = st.number_input(
            "Clutter Score",
            min_value=-3.0,
            max_value=2.0,
            value=-1.5,
            step=0.1,
            help="Visual clutter metric (negative = cleaner images)"
        )

        edge_density = st.number_input(
            "Edge Density",
            min_value=0.0,
            max_value=0.05,
            value=0.015,
            step=0.001,
            format="%.4f",
            help="Image sharpness metric (0-0.05)"
        )

        bg_white_pct = st.number_input(
            "White Background %",
            min_value=0.0,
            max_value=1.0,
            value=0.75,
            step=0.05,
            format="%.2f",
            help="Percentage of white/neutral background (0-1)"
        )

    with col2:
        st.markdown("##### Product Metrics")
        color_entropy = st.number_input(
            "Color Entropy",
            min_value=0.0,
            max_value=1.0,
            value=0.65,
            step=0.05,
            format="%.2f",
            help="Color diversity metric (0-1)"
        )

        sd_price = st.number_input(
            "Price ($)",
            min_value=0.0,
            max_value=1000.0,
            value=29.99,
            step=0.01,
            format="%.2f",
            help="Product price in USD"
        )

        sd_rating_pct_5 = st.number_input(
            "5-Star Rating %",
            min_value=0.0,
            max_value=100.0,
            value=75.0,
            step=1.0,
            format="%.1f",
            help="Percentage of 5-star reviews (0-100%)"
        )

    if st.button("🔮 Predict BSR", type="primary"):
        payload = {
            "image_count": image_count,
            "clutter_score": clutter_score,
            "edge_density": edge_density,
            "bg_white_pct": bg_white_pct,
            "color_entropy": color_entropy,
            "sd_price": sd_price,
            "sd_rating_pct_5": sd_rating_pct_5
        }
        try:
            r = requests.post(f"{API_BASE}/predict", json=payload, timeout=10)
            r.raise_for_status()
            result = r.json()

            st.success("✅ Prediction successful!")

            # Display results in metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    "Predicted BSR",
                    f"#{int(result['predicted_bsr']):,}",
                    help="Best Seller Rank (lower is better)"
                )
            with col2:
                st.metric(
                    "Log(BSR)",
                    f"{result['predicted_bsr_log']:.2f}",
                    help="Log-transformed BSR (model's native output)"
                )
            with col3:
                # Simple ranking interpretation
                rank = int(result['predicted_bsr'])
                if rank <= 100:
                    tier = "🏆 Top Seller"
                    color = "green"
                elif rank <= 1000:
                    tier = "⭐ Good Seller"
                    color = "blue"
                elif rank <= 10000:
                    tier = "📈 Average Seller"
                    color = "orange"
                else:
                    tier = "📉 Low Seller"
                    color = "red"

                st.metric("Performance Tier", tier)

            st.info(result['interpretation'])

        except requests.exceptions.RequestException as e:
            st.error(f"❌ API request failed: {e}")
            st.info("Make sure the FastAPI server is running on http://localhost:8000")


# -------------------------------------------------
# Tab 2: Batch Prediction
# -------------------------------------------------
with tab_batch:
    st.subheader("Batch Prediction from CSV")

    st.markdown("""
    Upload a CSV file with the following columns:
    - `image_count` - Number of product images
    - `clutter_score` - Visual clutter metric
    - `edge_density` - Image sharpness
    - `bg_white_pct` - White background percentage
    - `color_entropy` - Color diversity
    - `sd_price` - Product price
    - `sd_rating_pct_5` - 5-star rating percentage

    The app will send all rows to the FastAPI backend and return BSR predictions.
    """)

    # Sample template download
    st.markdown("**Need a template?** Download sample CSV:")
    sample_df = pd.DataFrame([
        {
            "image_count": 18,
            "clutter_score": -1.5,
            "edge_density": 0.015,
            "bg_white_pct": 0.75,
            "color_entropy": 0.65,
            "sd_price": 29.99,
            "sd_rating_pct_5": 75.0
        },
        {
            "image_count": 24,
            "clutter_score": -2.0,
            "edge_density": 0.020,
            "bg_white_pct": 0.90,
            "color_entropy": 0.55,
            "sd_price": 49.99,
            "sd_rating_pct_5": 85.0
        },
        {
            "image_count": 12,
            "clutter_score": -0.5,
            "edge_density": 0.010,
            "bg_white_pct": 0.50,
            "color_entropy": 0.70,
            "sd_price": 19.99,
            "sd_rating_pct_5": 60.0
        }
    ])

    csv_template = sample_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Download Sample CSV",
        data=csv_template,
        file_name="sample_batch_input.csv",
        mime="text/csv",
    )

    st.markdown("---")

    uploaded_file = st.file_uploader("📁 Upload CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            df = None

        required_cols = [
            "image_count",
            "clutter_score",
            "edge_density",
            "bg_white_pct",
            "color_entropy",
            "sd_price",
            "sd_rating_pct_5"
        ]

        if df is not None:
            missing = [c for c in required_cols if c not in df.columns]
            if missing:
                st.error(f"❌ Missing required columns: {missing}")
                st.info(f"Required columns: {', '.join(required_cols)}")
            else:
                st.success("✅ CSV format validated!")
                st.write("**Preview of uploaded data:**")
                st.dataframe(df.head(10), use_container_width=True)

                if st.button("🚀 Run Batch Prediction", type="primary"):
                    records = df[required_cols].to_dict(orient="records")

                    # Map to API field names (same names, so direct pass)
                    items = records

                    with st.spinner(f"Processing {len(items)} products..."):
                        try:
                            r = requests.post(
                                f"{API_BASE}/batch_predict", json=items, timeout=60
                            )
                            r.raise_for_status()
                            preds = r.json().get("predictions", [])
                            if not preds:
                                st.warning("No predictions returned.")
                            else:
                                # Extract BSR predictions
                                bsr_predictions = [p["predicted_bsr"] for p in preds]
                                df_out = df.copy()
                                df_out["predicted_bsr"] = bsr_predictions

                                # Add performance tier
                                def classify_tier(bsr):
                                    if bsr <= 100:
                                        return "Top Seller"
                                    elif bsr <= 1000:
                                        return "Good Seller"
                                    elif bsr <= 10000:
                                        return "Average Seller"
                                    else:
                                        return "Low Seller"

                                df_out["performance_tier"] = df_out["predicted_bsr"].apply(classify_tier)

                                st.success(f"✅ Batch predictions completed: {len(preds)} products")

                                # Display results
                                st.write("**Results:**")
                                st.dataframe(
                                    df_out[required_cols + ["predicted_bsr", "performance_tier"]].head(20),
                                    use_container_width=True
                                )

                                # Summary statistics
                                st.write("**Summary Statistics:**")
                                col1, col2, col3, col4 = st.columns(4)
                                with col1:
                                    st.metric("Total Products", len(df_out))
                                with col2:
                                    st.metric("Avg Predicted BSR", f"{df_out['predicted_bsr'].mean():.0f}")
                                with col3:
                                    st.metric("Best BSR", f"#{df_out['predicted_bsr'].min():.0f}")
                                with col4:
                                    st.metric("Worst BSR", f"#{df_out['predicted_bsr'].max():.0f}")

                                # Performance tier distribution
                                tier_counts = df_out["performance_tier"].value_counts()
                                st.write("**Performance Tier Distribution:**")
                                st.bar_chart(tier_counts)

                                # Download results
                                csv_bytes = df_out.to_csv(index=False).encode("utf-8")
                                st.download_button(
                                    "📥 Download Full Results (CSV)",
                                    data=csv_bytes,
                                    file_name="batch_predictions.csv",
                                    mime="text/csv",
                                )

                        except requests.exceptions.RequestException as e:
                            st.error(f"❌ Batch prediction request failed: {e}")
                            st.info("Make sure the FastAPI server is running on http://localhost:8000")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; font-size: 12px;'>
<p>CAP 3764 - Advanced Data Science | Team 1 | Fall 2025</p>
<p>API Documentation: <a href="http://localhost:8000/docs" target="_blank">http://localhost:8000/docs</a></p>
</div>
""", unsafe_allow_html=True)
