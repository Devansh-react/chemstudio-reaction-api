from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from predictor import ReactionPredictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading ChemStudio model...")
    app.state.predictor = ReactionPredictor()
    print("ChemStudio API Ready")
    yield


app = FastAPI(
    title="ChemStudio Reaction API",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    reactants: str
    mechanism: str


@app.get("/")
def home():
    return {
        "status": "running",
        "model": "flan-t5-mech-uspto-31k",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
    }


@app.post("/predict")
def predict(req: PredictionRequest):

    prediction = app.state.predictor.predict(
        reactants=req.reactants,
        mechanism=req.mechanism,
    )

    return {
        "success": True,
        "prediction": prediction,
        "reactants": req.reactants,
        "mechanism": req.mechanism,
    }