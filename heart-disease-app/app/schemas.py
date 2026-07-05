from pydantic import BaseModel, Field
from typing import Dict, List


class PatientInput(BaseModel):
    """
    A single patient's clinical features, using the original UCI Cleveland
    Heart Disease encoding (not the commonly-recoded 0-indexed variant).
    """
    age: float = Field(..., ge=1, le=120, description="Age in years")
    sex: int = Field(..., ge=0, le=1, description="0 = female, 1 = male")
    cp: int = Field(..., ge=1, le=4, description="Chest pain type: 1=typical angina, 2=atypical angina, 3=non-anginal pain, 4=asymptomatic")
    trestbps: float = Field(..., gt=0, description="Resting blood pressure (mmHg)")
    chol: float = Field(..., gt=0, description="Serum cholesterol (mg/dl)")
    fbs: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl: 0=no, 1=yes")
    restecg: int = Field(..., ge=0, le=2, description="Resting ECG: 0=normal, 1=ST-T abnormality, 2=LV hypertrophy")
    thalach: float = Field(..., gt=0, description="Max heart rate achieved")
    exang: int = Field(..., ge=0, le=1, description="Exercise-induced angina: 0=no, 1=yes")
    oldpeak: float = Field(..., ge=0, description="ST depression induced by exercise relative to rest")
    slope: int = Field(..., ge=1, le=3, description="Slope of peak exercise ST segment: 1=upsloping, 2=flat, 3=downsloping")
    ca: int = Field(..., ge=0, le=3, description="Number of major vessels colored by fluoroscopy")
    thal: int = Field(..., description="Thallium stress test result: 3=normal, 6=fixed defect, 7=reversible defect")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "age": 60, "sex": 1, "cp": 4, "trestbps": 145, "chol": 282,
                    "fbs": 0, "restecg": 2, "thalach": 142, "exang": 1,
                    "oldpeak": 2.8, "slope": 2, "ca": 2, "thal": 7
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="0 = no disease predicted, 1 = disease predicted")
    probability: float = Field(..., description="Predicted probability of heart disease (class 1)")
    per_tree_probabilities: List[float] = Field(..., description="Individual P(disease) vote from each of the 200 trees")
    feature_importances: Dict[str, float] = Field(..., description="Global feature importances from the trained forest")


class ModelInfo(BaseModel):
    feature_names: List[str]
    feature_importances: Dict[str, float]
    n_trees: int
