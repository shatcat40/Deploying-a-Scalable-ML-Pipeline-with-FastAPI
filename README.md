# Census Income Prediction API

[![Python CI](https://github.com/shatcat40/Deploying-a-Scalable-ML-Pipeline-with-FastAPI/actions/workflows/manual.yml/badge.svg?branch=main)](https://github.com/shatcat40/Deploying-a-Scalable-ML-Pipeline-with-FastAPI/actions/workflows/manual.yml)

A Random Forest classifier predicts whether annual income exceeds $50,000 from 14 Census fields. The project pairs a reproducible training pipeline with a local FastAPI service and evaluates the classifier across 101 groups in the test data.

**The model achieved 85.69% accuracy on 6,513 held-out records.** It identified 61.86% of people who earned more than $50,000. That gap illustrates why the project reports recall and subgroup performance alongside accuracy.

[Model card](model_card.md) · [All slice results](slice_output.txt) · [API screenshot](screenshots/local_api.png)

## Run locally

The repository includes a trained model and fitted encoders. You can start the API without retraining. Only load pickle files from a source you trust.

### 1. Set up the environment

Run these commands in Ubuntu or WSL with Git and Conda installed. The project was tested with Python 3.10.22, pandas 2.2.2, scikit-learn 1.5.1 and FastAPI 0.112.0.

```bash
git clone https://github.com/shatcat40/Deploying-a-Scalable-ML-Pipeline-with-FastAPI.git
cd Deploying-a-Scalable-ML-Pipeline-with-FastAPI
conda env create -f environment.yml
conda activate fastapi
```

If you use PyCharm, open the repository folder and select the existing `fastapi` environment as the project interpreter. Run the remaining commands from the repository root.

### 2. Start the server

```bash
python -m uvicorn main:app --reload
```

Once startup completes, open [Swagger UI](http://127.0.0.1:8000/docs) to inspect the request schema and try either endpoint. Keep this terminal open while running the client.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Returns a welcome message. |
| POST | `/data/` | Accepts one Census record and returns a predicted income bracket. |

### 3. Run the client

Open a second terminal in the repository root.

```bash
conda activate fastapi
python local_api.py
```

The included [client](local_api.py) sends both requests. The recorded run with the supplied model returned the following output.

```text
GET Request
Status Code: 200
Result: Welcome to the Census Income Prediction API!

POST Request
Status Code: 200
Result: <=50K
```

### 4. Try your own prediction

In Swagger UI, expand **POST /data/**, select **Try it out**, edit the sample below and select **Execute**. Supply all 14 fields and omit the target field, `salary`. Keep the dataset's spelling of `fnlgt` and the hyphens in field names.

```json
{
  "age": 37,
  "workclass": "Private",
  "fnlgt": 178356,
  "education": "HS-grad",
  "education-num": 10,
  "marital-status": "Married-civ-spouse",
  "occupation": "Prof-specialty",
  "relationship": "Husband",
  "race": "White",
  "sex": "Male",
  "capital-gain": 0,
  "capital-loss": 0,
  "hours-per-week": 40,
  "native-country": "United-States"
}
```

A successful request returns HTTP 200 with either `{"result":"<=50K"}` or `{"result":">50K"}`. If a required field is missing or a value fails type validation, check the HTTP 422 response for the affected field. Press **Ctrl+C** in the server terminal when finished.

## Reproduce training and evaluation

Stop the server before replacing its model files. With the environment active, run the training script from the repository root.

```bash
python train_model.py
```

This command overwrites the saved artifacts and slice report. Restart the server to use the newly trained model.

1. [train_model.py](train_model.py) splits the 32,561 rows in [census.csv](data/census.csv) into 26,048 training and 6,513 test records. Stratifying by salary preserves class proportions. The split uses a random seed of 42.
2. [ml/data.py](ml/data.py) fits the encoders on training data. Eight categorical inputs expand into 102 indicator columns. Six numerical inputs bring the total to 108 features. The pipeline treats `?` as a category where it appears in training.
3. [ml/model.py](ml/model.py) trains 100 trees with balanced class weights and a random seed of 42. The pipeline saves the classifier, feature encoder and label binarizer in `model/` as `model.pkl`, `encoder.pkl` and `lb.pkl`.
4. The pipeline reloads the artifacts, evaluates the classifier on the test set and writes precision, recall, F1 and observation counts for each observed categorical value to [slice_output.txt](slice_output.txt).

## Test results and limitations

The positive class is `>50K`. Predicting the majority class for every record would correctly classify 4,945 people. The model correctly classified 5,581, an improvement of 636 predictions.

| Metric | Held-out result |
| --- | ---: |
| Majority-class accuracy | 75.93% |
| Model accuracy | 85.69% |
| Precision | 74.39% |
| Recall | 61.86% |
| F1 score | 67.55% |

Of the 1,568 people in the positive class, the model identified 970 and missed 598. Recall varied across occupations, from 12.50% for `Other-service` to 78.89% for `Prof-specialty` in these two examples.

Interpret small groups cautiously. The evaluator uses `zero_division=1`, so an undefined metric can appear as 100%. The reported count includes everyone in the slice, while recall depends on the number of actual positives.

This educational project uses historical data and sensitive demographic fields. Avoid using it for decisions about employment, compensation, lending or housing. See the [model card](model_card.md) for subgroup findings, limitations and recommendations.

## Run the automated checks

The Conda environment includes Pytest. Install the same Flake8 version used by the workflow, then run both checks.

```bash
python -m pip install flake8==7.4.1
python -m pytest test_ml.py -v
python -m flake8 . --count --max-complexity=10 --max-line-length=127 --statistics
```

The [test suite](test_ml.py) covers label conversion, preprocessing, training, inference, metric calculations and prediction consistency after saving and reloading a model. The seven test cases run independently of the API server. Use the client above to check the live endpoints.

[GitHub Actions](.github/workflows/manual.yml) runs Flake8 and Pytest on Python 3.10 for pushes and pull requests targeting `main`.

[Unit test results](screenshots/unit_test.png) · [Passing CI workflow](screenshots/continuous_integration.png) · [License](LICENSE.txt)
