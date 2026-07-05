# Heart Disease Risk — Full-Stack Demo

A small full-stack app that serves live predictions from a 200-tree Random
Forest trained on the classic UCI Cleveland Heart Disease dataset (303
patients), with a frontend that visualizes what the model is actually doing —
per-tree votes, feature importances, and a live risk readout.

**Educational demo only — not a diagnostic tool. Do not use for real medical decisions.**

## Stack

- **Backend:** FastAPI + scikit-learn. Loads the real trained pipeline
  (`app/model/final_pipeline_cleaned.pkl`) with `joblib` and runs the actual
  `.predict_proba()` — nothing about the model is reimplemented or
  approximated.
- **Frontend:** Plain HTML/CSS/JS (no build step), served as static files by
  the same FastAPI app. Calls the backend over `fetch()`.

## Project layout

```
heart-disease-app/
├── app/
│   ├── main.py            # FastAPI app + routes
│   ├── model_service.py    # loads the pipeline, runs predictions
│   ├── schemas.py           # request/response validation
│   └── model/
│       └── final_pipeline_cleaned.pkl
├── static/                  # frontend (index.html, styles.css, app.js)
├── tests/
│   └── test_api.py
├── .vscode/                 # launch config + settings (F5 to run)
├── requirements.txt
├── requirements-dev.txt
├── Dockerfile
├── Procfile
└── README.md
```

## Run it locally (VS Code)

1. Open this folder in VS Code.
2. Open a terminal and create a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Activate it:
   - macOS/Linux: `source .venv/bin/activate`
   - Windows (PowerShell): `.venv\Scripts\Activate.ps1`

3. Install dependencies:

   ```bash
   pip install -r requirements.txt -r requirements-dev.txt
   ```

4. Run the server:

   ```bash
   uvicorn app.main:app --reload
   ```

   Or press **F5** in VS Code — a "FastAPI: uvicorn (debug)" launch config is
   already set up in `.vscode/launch.json`.

5. Open **http://localhost:8000** in your browser. The interactive API docs
   (Swagger UI) are at **http://localhost:8000/docs**.

## Run the tests

```bash
pytest -v
```

Or use the "Pytest: run all tests" configuration in the VS Code Run panel.
The tests check the two preset patients against known ground-truth
probabilities, so a passing suite confirms the API is serving the real model
correctly.

## API

| Method | Path              | Description                                   |
|--------|-------------------|------------------------------------------------|
| GET    | `/api/health`     | Liveness check                                 |
| GET    | `/api/model-info` | Feature names + global feature importances     |
| POST   | `/api/predict`    | Takes a patient's 13 features, returns a prediction |

Example request body for `/api/predict`:

```json
{
  "age": 60, "sex": 1, "cp": 4, "trestbps": 145, "chol": 282,
  "fbs": 0, "restecg": 2, "thalach": 142, "exang": 1,
  "oldpeak": 2.8, "slope": 2, "ca": 2, "thal": 7
}
```

Field encodings (original UCI Cleveland scheme, not the 0-indexed Kaggle
recode): `cp` 1–4 = typical angina / atypical angina / non-anginal pain /
asymptomatic. `restecg` 0–2 = normal / ST-T abnormality / LV hypertrophy.
`slope` 1–3 = upsloping / flat / downsloping. `thal` = 3 normal / 6 fixed
defect / 7 reversible defect. Full descriptions are in `app/schemas.py`.

## Deployment

### Option A — Docker (works on Render, Railway, Fly.io, Cloud Run, etc.)

```bash
docker build -t heart-disease-app .
docker run -p 8000:8000 heart-disease-app
```

Most container platforms auto-detect the `Dockerfile` — just point them at
this repo and deploy. They typically inject a `PORT` environment variable,
which the Dockerfile's `CMD` already respects.

### Option B — Native Python buildpack (Railway/Heroku-style)

The included `Procfile` covers this:

```
web: uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
```

Just make sure the platform installs from `requirements.txt` during its
build step.

### Before deploying to production

- Tighten the CORS policy in `app/main.py` (`allow_origins=["*"]` is fine for
  local/classroom use, but restrict it to your real frontend origin in
  production).
- This is a stateless, single-model API — no database or secrets are
  involved, so there's nothing else to configure.

## Why the frontend calls an API instead of running the model in JS

An earlier version of this demo re-implemented the Random Forest in
client-side JavaScript (useful for a zero-install single-file demo). This
version instead calls a real backend running the actual scikit-learn
pipeline — the more correct and maintainable approach for anything meant to
be deployed: one source of truth for the model, easy to retrain/redeploy
without touching frontend code, and no risk of floating-point drift between
two independent implementations.
