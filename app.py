from fastapi import FastAPI
from pydantic import BaseModel
from predictor import ReactionPredictor

app = FastAPI(
    title="ChemStudio Reaction API",
    version="1.0.0"
)

print("Loading model...")

predictor = ReactionPredictor()

print("API Ready")


class PredictionRequest(BaseModel):
    reactants: str
    mechanism: str


@app.get("/")
def home():
    return {
        "status": "running",
        "model": "flan-t5-mech-uspto-31k"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/predict")
def predict(req: PredictionRequest):

    prediction = predictor.predict(
        reactants=req.reactants,
        mechanism=req.mechanism,
    )

    return {
        "success": True,
        "prediction": prediction,
        "reactants": req.reactants,
        "mechanism": req.mechanism,
    }