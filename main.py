import os

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from ml.data import apply_label, process_data
from ml.model import inference, load_model


# DO NOT MODIFY
class Data(BaseModel):
    age: int = Field(..., example=37)
    workclass: str = Field(..., example="Private")
    fnlgt: int = Field(..., example=178356)
    education: str = Field(..., example="HS-grad")
    education_num: int = Field(..., example=10, alias="education-num")
    marital_status: str = Field(
        ..., example="Married-civ-spouse", alias="marital-status"
    )
    occupation: str = Field(..., example="Prof-specialty")
    relationship: str = Field(..., example="Husband")
    race: str = Field(..., example="White")
    sex: str = Field(..., example="Male")
    capital_gain: int = Field(..., example=0, alias="capital-gain")
    capital_loss: int = Field(..., example=0, alias="capital-loss")
    hours_per_week: int = Field(..., example=40, alias="hours-per-week")
    native_country: str = Field(..., example="United-States", alias="native-country")


# Determine the project and model directories
project_path = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.join(project_path, "model")

# Load the fitted categorical encoder
encoder_path = os.path.join(model_dir, "encoder.pkl")
encoder = load_model(encoder_path)

# Load the trained Random Forest Classifier
model_path = os.path.join(model_dir, "model.pkl")
model = load_model(model_path)


# Initialize the FastAPI application
app = FastAPI(
    title="Census Income Prediction API",
    description="Predict annual income classifications using a trained Random Forest Classifier.",
    version="1.0.0"
)


@app.get("/")
async def get_root():
    """Return a welcome message."""
    return {"message": "Welcome to the Census Income Prediction API!"}


@app.post("/data/")
async def post_inference(data: Data):
    # DO NOT MODIFY: turn the Pydantic model into a dict.
    data_dict = data.dict()
    # DO NOT MODIFY: clean up the dict to turn it into a Pandas DataFrame.
    # The data has names with hyphens and Python does not allow those as variable names.
    # Here it uses the functionality of FastAPI/Pydantic/etc to deal with this.
    data = {k.replace("_", "-"): [v] for k, v in data_dict.items()}
    data = pd.DataFrame.from_dict(data)

    cat_features = [
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native-country",
    ]
    # Preprocess incoming data using the fitted encoder
    data_processed, _, _, _ = process_data(
        data,
        categorical_features=cat_features,
        training=False,
        encoder=encoder
    )

    # Generate a salary classification
    _inference = inference(model, data_processed)

    # Return a human-readable prediction
    return {"result": apply_label(_inference)}
