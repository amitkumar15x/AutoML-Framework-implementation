import os
import joblib
import pandas as pd
import streamlit as st
from pipeline import run_automl_pipeline, generate_synthetic_data
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

st.set_page_config(page_title="Production AutoML Portal", layout="wide", page_icon="⚙️")

st.title("⚙️ Lightweight Production AutoML Framework")
st.write(
    "Upload any tabular dataset, let the pipeline handle preprocessing, "
    "optimize machine learning architectures via Optuna, and download your exportable model."
)

st.sidebar.header("Configuration Panel")
n_trials = st.sidebar.slider("Optuna Search Trials (Per Model)", min_value=3, max_value=50, value=10)
test_size = st.sidebar.slider("Validation Holdout Ratio", min_value=0.1, max_value=0.4, value=0.2, step=0.05)

uploaded_file = st.file_uploader("Upload a Tabular Dataset (CSV Format)", type=["csv"])

demo_selection = st.selectbox(
    "Or use a Synthetic Demo Dataset instead:",
    ["-- Select Demo --", "Classification Demo Dataset", "Regression Demo Dataset"]
)

df = None
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.success(f"Successfully parsed input file ({df.shape[0]} rows, {df.shape[1]} features)")
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
elif "Demo" in demo_selection:
    task_type = "classification" if "Classification" in demo_selection else "regression"
    df = generate_synthetic_data(task_type=task_type)
    st.info(f"Loaded synthetic {task_type} DataFrame for simulation.")

if df is not None:
    st.subheader("Data Overview")
    st.dataframe(df.head(5), width="stretch")
    
    if st.button("🚀 Run AutoML Framework", width="stretch"):
        st.markdown("---")
        
        with st.status("Initializing Processing & Optimization Engine...", expanded=True) as status:
            try:
                status.write("Analyzing features, auto-detecting targets, and cleaning tables...")
                
                model_path, scores = run_automl_pipeline(
                    df=df, 
                    target_col=None, 
                    n_trials=n_trials, 
                    save_dir="models"
                )
                
                status.write("Loading metrics, wrapping and optimizing models...")
                status.update(label="Optimization Complete!", state="complete", expanded=False)
                st.success("AutoML pipeline finished running successfully!")
                
                best_pipeline = joblib.load(model_path)
                winning_model_class = best_pipeline.model.__class__.__name__
                
                st.subheader("🏆 Execution Summary & Leaderboard")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Auto-Detected Target", value=f"'{best_pipeline.target_col}'")
                with col2:
                    st.metric("Winning Framework Selected", value=winning_model_class)
                
                st.write("### Model Performance Comparison")
                leaderboard_df = pd.DataFrame(list(scores.items()), columns=["Model Architecture", "Optimization Score"])
                leaderboard_df = leaderboard_df.sort_values(by="Optimization Score", ascending=False).reset_index(drop=True)
                st.dataframe(leaderboard_df, width="stretch")
                
                with open(model_path, "rb") as file_data:
                    st.download_button(
                        label="⬇️ Download Unified Model Pipeline (.pkl)",
                        data=file_data,
                        file_name="best_model.pkl",
                        mime="application/octet-stream",
                        width="stretch"
                    )
                
                st.subheader("💡 Using Your Exported Model")
                st.code(f"""
import joblib
import pandas as pd

pipeline = joblib.load("best_model.pkl")

raw_data = pd.read_csv("new_inference_data.csv") 
predictions = pipeline.predict(raw_data)
                """, language="python")

            except Exception as pipeline_err:
                status.update(label="Pipeline Execution Failed", state="error")
                st.error(f"Error during optimization pipeline: {pipeline_err}")