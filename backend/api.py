import os
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pipeline import run_automl_pipeline

app = FastAPI(title="AutoML Backend API")

# Enable CORS so your frontend (localhost:5173) can communicate with it
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/run-automl")
async def run_automl_api(file: UploadFile = File(...), n_trials: int = Form(10)):
    try:
        # Save uploaded file temporarily
        temp_path = "temp_uploaded.csv"
        with open(temp_path, "wb") as buffer:
            buffer.write(await file.read())
            
        df = pd.read_csv(temp_path)
        
        # Run your backend AutoML pipeline
        model_path, scores = run_automl_pipeline(
            df=df, 
            target_col=None, 
            n_trials=n_trials, 
            save_dir="models"
        )
        
        # Clean up temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        return {
            "status": "success",
            "model_path": model_path,
            "scores": scores,
            "download_url": "http://localhost:8000/download"
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/download")
def download_model():
    path = os.path.join("models", "best_model.pkl")
    if os.path.exists(path):
        return FileResponse(path, media_type="application/octet-stream", filename="best_model.pkl")
    return JSONResponse(status_code=404, content={"error": "Model artifact not found. Run AutoML first."})