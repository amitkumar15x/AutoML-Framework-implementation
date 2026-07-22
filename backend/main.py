import io
import os
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pipeline import run_automl_pipeline

app = FastAPI(title="AutoML Framework API", version="1.0.0")

# Enable CORS for local React development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Folder to store the model artifact
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")

@app.get("/")
async def root():
    """
    Simple health check / welcome route.
    """
    return {
        "message": "AutoML Backend API is running successfully!",
        "docs_url": "http://127.0.0.1:8000/docs"
    }

@app.post("/analyze")
async def analyze_csv(file: UploadFile = File(...)):
    """
    Parses the uploaded CSV file and returns the list of columns to React.
    """
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
    
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents), nrows=5) # Load only first few rows to be extremely fast
        return {"columns": df.columns.tolist()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process CSV: {str(e)}")

@app.post("/train")
async def train_model(
    file: UploadFile = File(...),
    target_column: str = Form(None), # Made optional to allow zero-click automation!
    n_trials: int = Form(10)
):
    """
    Executes the AutoML training pipeline on the uploaded file and returns performance scores.
    """
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        # Only validate if the user explicitly provided a target column name
        if target_column and target_column not in df.columns:
            raise HTTPException(status_code=400, detail=f"Target column '{target_column}' not found.")
        
        # Run backend AutoML engine (pipeline.py auto-detects if target_column is None)
        model_path, scores = run_automl_pipeline(
            df=df, 
            target_col=target_column, 
            n_trials=n_trials, 
            save_dir=MODEL_DIR
        )
        
        # Determine the winner
        best_model = max(scores, key=scores.get)
        
        return {
            "status": "success",
            "leaderboard": scores,
            "best_model": best_model.upper()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AutoML Run failed: {str(e)}")

@app.get("/download")
async def download_model():
    """
    Downloads the serialized pipeline (.pkl file) containing the fitted transformations & model.
    """
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=404, detail="No optimized model found. Please run training first.")
    
    return FileResponse(
        path=MODEL_PATH, 
        filename="best_model.pkl", 
        media_type="application/octet-stream"
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)