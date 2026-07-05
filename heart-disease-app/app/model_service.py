"""
Loads the trained scikit-learn pipeline once at startup and exposes a
clean predict() method. This runs the *actual* fitted pipeline (imputer ->
scaler -> RandomForestClassifier) directly via scikit-learn -- there is no
reimplementation or approximation anywhere in this module.
"""
from pathlib import Path
import warnings

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).parent / "model" / "final_pipeline_cleaned.pkl"


class ModelService:
    def __init__(self, model_path: Path = MODEL_PATH):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.pipeline = joblib.load(model_path)

        self.imputer = self.pipeline.named_steps["imputer"]
        self.scaler = self.pipeline.named_steps["scaler"]
        self.model = self.pipeline.named_steps["model"]
        self.feature_names = list(self.imputer.feature_names_in_)

    def feature_importances(self) -> dict:
        return dict(zip(self.feature_names, self.model.feature_importances_.tolist()))

    def predict(self, features: dict) -> dict:
        row = pd.DataFrame([features], columns=self.feature_names)

        # Real, exact prediction -- no shortcuts.
        proba = self.pipeline.predict_proba(row)[0]
        prediction = int(self.pipeline.predict(row)[0])

        # Per-tree votes, for the "what did each tree say" visualization.
        # Uses the same imputed + scaled input the forest itself sees.
        transformed = self.scaler.transform(self.imputer.transform(row))
        per_tree = [
            float(estimator.predict_proba(transformed)[0][1])
            for estimator in self.model.estimators_
        ]

        return {
            "prediction": prediction,
            "probability": float(proba[1]),
            "per_tree_probabilities": per_tree,
            "feature_importances": self.feature_importances(),
        }


# Singleton instance, loaded once when the app starts.
model_service = ModelService()
