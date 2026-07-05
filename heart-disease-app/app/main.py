from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.schemas import PatientInput, PredictionResponse, ModelInfo
from app.model_service import model_service

app = FastAPI(
    title="Heart Disease Risk API",
    description="Serves predictions from a Random Forest trained on the "
                 "UCI Cleveland Heart Disease dataset. Educational demo only "
                 "-- not for real medical use.",
    version="1.0.0",
)

# Permissive by default for local dev / classroom use. If you deploy the
# frontend on a different origin than the API, tighten this to that origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/model-info", response_model=ModelInfo)
def model_info():
    return ModelInfo(
        feature_names=model_service.feature_names,
        feature_importances=model_service.feature_importances(),
        n_trees=len(model_service.model.estimators_),
    )


@app.post("/api/predict", response_model=PredictionResponse)
def predict(patient: PatientInput):
    result = model_service.predict(patient.model_dump())
    return result


# Serve the static frontend. Registered last so it never shadows the
# /api/* routes above.
STATIC_DIR = Path(__file__).parent.parent / "static"
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
