# Model Card — Census Income Classification

## Model Details

This project implements a supervised binary classification model
that predicts whether an individual's annual income exceeds
$50,000 using demographic, educational, occupational, and
financial information from a Census dataset.

The model was developed using Python 3.10.22 and Scikit-learn
1.5.1. A Random Forest Classifier was selected because of its
ability to capture nonlinear relationships and interactions
between features without requiring feature scaling.

The classifier was configured with 100 decision trees, a random
state of 42 for reproducibility, balanced class weights to
address class imbalance, and parallel processing enabled through
the n_jobs parameter.

The original dataset contained 14 independent variables.
Six numerical features were retained, while eight categorical
features were transformed using one-hot encoding. This resulted
in a processed feature matrix containing 108 input features.

The target variable, salary, was transformed using a
LabelBinarizer, with incomes of $50,000 or less represented
by 0 and incomes greater than $50,000 represented by 1.

The trained model, OneHotEncoder, and LabelBinarizer were
serialized using Python's Pickle module to support consistent
preprocessing and model inference during deployment.

## Intended Use

This model was developed for educational and experimental
purposes to demonstrate the construction, evaluation, and
deployment of a supervised machine learning classification
pipeline using FastAPI.

The intended users include students, data analysts, and
machine learning practitioners interested in exploring income
classification, model deployment, automated testing, and
performance evaluation across demographic data slices.

The model may also be used to investigate relationships between
demographic, educational, occupational, and financial features
and income classifications within the provided Census dataset.

The model should not be used to make automated decisions
regarding employment, lending, insurance eligibility, housing,
or other high-impact decisions affecting individuals. Its
predictions are subject to limitations associated with historical
data, class imbalance, demographic representation, and observed
differences in classification performance across population
groups.

## Training Data

The model was trained using the publicly available Census
income dataset provided with the project starter repository.
The original dataset contained 32,561 observations and 15
columns, consisting of 14 independent variables and one
target variable named salary.

The independent variables included demographic, educational,
occupational, and financial information. Six features were
numerical, and eight features were categorical.

During exploratory data analysis, 2,399 observations,
representing approximately 7.37% of the original dataset,
were identified as containing missing information represented
by question mark placeholders. These placeholders occurred
within the workclass, occupation, and native-country features.
They were retained as separate categorical values to preserve
observations and avoid introducing assumptions through
imputation.

The dataset also contained 24 additional occurrences of
duplicate records. These observations were retained because
the dataset lacked a unique individual identifier that could
establish whether identical records represented the same
individual.

The dataset was divided using a stratified 80/20 train-test
split with a random state of 42. Stratification preserved
approximately the original salary class distribution across
both datasets.

The training dataset contained 26,048 observations, with
approximately 75.92% belonging to the lower-income category
and 24.08% belonging to the higher-income category.

Categorical features were transformed using a OneHotEncoder
fitted exclusively on the training dataset. The resulting
training feature matrix contained 108 numerical features.

## Evaluation Data

The model was evaluated using a held-out testing dataset
containing 6,513 observations, representing approximately 20%
of the original Census dataset.

The testing dataset contained 4,945 individuals earning
$50,000 or less annually and 1,568 individuals earning more
than $50,000 annually. These categories represented approximately
75.93% and 24.07% of the testing observations, respectively.

The OneHotEncoder and LabelBinarizer fitted during training
were reused to transform the testing dataset. This approach
maintained consistent feature representations and prevented
preprocessing transformations from learning information from
the testing dataset.

The trained Random Forest Classifier was serialized, reloaded,
and used to generate predictions for all 6,513 testing
observations. Predictions were compared against known salary
classifications to evaluate model performance.

Additional performance evaluations were conducted across 101
categorical data slices representing employment classification,
education, marital status, occupation, household relationship,
race, sex, and native country. The results of these evaluations
are documented in slice_output.txt.

## Metrics

Model performance was evaluated using accuracy, precision,
recall, and F1 score. Individuals earning more than $50,000
annually were designated as the positive class, while
individuals earning $50,000 or less annually were designated
as the negative class.

### Overall Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 85.69% |
| Precision | 74.39% |
| Recall | 61.86% |
| F1 Score | 67.55% |
| Majority-Class Baseline Accuracy | 75.93% |

Accuracy measures the proportion of correctly classified
observations. The model achieved an accuracy of 85.69%,
correctly classifying 5,581 of the 6,513 testing observations.

Precision measures the proportion of positive predictions
that were correct. The model achieved a precision of 74.39%.

Recall measures the proportion of actual positive observations
that were correctly identified. The model achieved a recall
of 61.86%.

The F1 score represents the harmonic mean of precision and
recall. The model achieved an F1 score of 67.55%.

The model exceeded the majority-class baseline accuracy by
approximately 9.77 percentage points, demonstrating improved
predictive performance over consistently predicting the most
frequently occurring salary classification.

### Confusion Matrix

| Actual Classification | Predicted <=50K | Predicted >50K |
|---|---:|---:|
| Actual <=50K | 4,611 | 334 |
| Actual >50K | 598 | 970 |

The model correctly classified 4,611 negative observations
and 970 positive observations. It generated 334 false
positives and 598 false negatives.

The model demonstrated stronger performance when identifying
individuals earning $50,000 or less, achieving a specificity
of approximately 93.25%. Approximately 38.14% of individuals
earning more than $50,000 were incorrectly classified within
the lower-income category.

### Performance Across Categorical Slices

Additional evaluations identified differences in model
performance across several categorical features.

| Feature | Category | Count | Precision | Recall | F1 Score |
|---|---|---:|---:|---:|---:|
| Education | Masters | 318 | 86.21% | 82.42% | 84.27% |
| Education | HS-grad | 2,120 | 59.39% | 40.12% | 47.89% |
| Occupation | Prof-specialty | 818 | 78.89% | 78.89% | 78.89% |
| Occupation | Other-service | 684 | 60.00% | 12.50% | 20.69% |
| Sex | Female | 2,158 | 76.84% | 55.51% | 64.45% |
| Sex | Male | 4,355 | 74.00% | 63.04% | 68.08% |
| Workclass | Unknown | 363 | 62.07% | 50.00% | 55.38% |

The model demonstrated substantial differences in predictive
performance across educational and occupational categories.
For example, individuals with master's degrees achieved an
F1 score of 84.27%, compared with 47.89% for high school
graduates.

The model also demonstrated a recall difference of 7.53
percentage points between male and female observations.
Individuals with missing employment classification information
experienced lower predictive performance than the overall
testing population.

These results indicate that aggregate performance metrics
can conceal meaningful differences in subgroup performance.
Complete categorical slice results are available in
slice_output.txt.

The metric calculations use zero_division=1, which assigns
a value of 1.0 when an individual metric is mathematically
undefined. Consequently, perfect scores within categories
containing very few observations or no positive cases should
be interpreted cautiously.

## Ethical Considerations

The Census dataset contains sensitive demographic information,
including race, sex, and native country. These characteristics
may reflect historical socioeconomic inequalities that influence
income distribution and employment opportunities.

Because the model learns patterns from historical observations,
it may reproduce or reinforce existing socioeconomic disparities.
The inclusion of sensitive demographic features introduces
additional concerns regarding fairness and potential
discrimination.

Performance evaluations across categorical data slices revealed
differences in classification performance among demographic,
educational, and occupational groups. For example, the model
achieved a recall of 55.51% for female observations and 63.04%
for male observations, representing a difference of 7.53
percentage points.

These observed differences warrant further investigation into
potential sources of bias, unequal representation, and differences
in underlying income distributions. The observed disparities
alone do not establish the causes of these differences.

The model should not be used to determine an individual's
employment eligibility, compensation, creditworthiness,
insurance eligibility, or access to essential services.

Any application beyond educational or experimental purposes
would require additional fairness assessments, independent
validation, privacy safeguards, and appropriate human oversight.

## Caveats and Recommendations

Several limitations should be considered when interpreting
the model's performance and evaluating its suitability for
future applications.

The original dataset exhibited class imbalance, with
approximately 75.92% of observations belonging to the
lower-income category. Although balanced class weights were
implemented during training, the model demonstrated lower
recall when identifying individuals earning more than $50,000.

Missing information was retained as a separate categorical
value during preprocessing. While this approach preserved
observations, missing information may influence model
performance and introduce additional uncertainty.

Duplicate records were retained because the dataset lacked
a unique individual identifier. Consequently, identical
observations may have appeared in both training and testing
datasets, potentially affecting evaluation results.

Some categorical slices contained very few observations,
limiting the reliability of their performance metrics.
Additionally, the use of zero_division=1 may produce misleading
perfect scores when precision, recall, or F1 score is undefined.

The model was evaluated using a single stratified train-test
split. Its performance across alternative data partitions
and independent datasets remains unverified.

The historical nature of the Census dataset may also limit
the model's applicability to current economic conditions,
income distributions, and employment patterns.

Future improvements should include stratified cross-validation,
hyperparameter optimization, classification threshold tuning,
and comparisons with alternative classification algorithms.
These improvements should be evaluated using training and
validation data while preserving an independent test dataset
for final performance evaluation.

Additional recommendations include evaluating alternative
missing-value treatments, investigating demographic fairness,
assessing the effects of sensitive features, and validating
the model using more recent and representative datasets.

If deployed beyond an educational environment, the model
should undergo continuous monitoring for data drift,
performance degradation, and emerging disparities across
demographic groups.
