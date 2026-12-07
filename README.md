# IT Project Effort Prediction

**A machine learning project for estimating IT project effort and supporting resource planning.**

## About the Project

Planning resources is an important part of IT project management. An incorrect effort estimate can lead to delays, poor resource allocation, and higher project costs.

This project uses an Artificial Neural Network (ANN) to predict the estimated effort of an IT project in **person-hours**.

The main goal is to support project managers in the early planning stage and help them make better decisions about project resources.

## Business Problem

Project effort estimation is often based on expert experience and previous projects. However, manual estimates may be different from one expert to another.

A machine learning model can help make this process more consistent by using project parameters to calculate an estimated number of person-hours.

The model is designed as a decision-support tool. It does not replace project managers or expert evaluation.

## Project Objectives

- Create a dataset with IT project parameters.
- Prepare and process the data for machine learning.
- Train and compare two Artificial Neural Network models.
- Select the best model based on validation results.
- Evaluate the final model on a separate test dataset.
- Develop a simple web application for making predictions.

## Dataset

The project uses a synthetic dataset with **1,400 records**.

Each record describes an IT project using several parameters, such as:

- Project complexity
- Number of project participants
- Number of integrations
- Number of functional requirements
- Project duration
- Other project characteristics

**Target variable:** `labor_hours` – the estimated project effort in person-hours.

The dataset was created for educational and demonstration purposes. It does not contain real company data or confidential project information.

## Machine Learning Approach

The project uses Artificial Neural Networks (ANN) for a regression task.

Two model architectures were trained and compared:

| Model | Architecture |
|---|---|
| ANN A | 32–16 neurons |
| ANN B | 64–32–16 neurons |

The models were compared using Mean Absolute Error (MAE) on the validation dataset. The model with the lower MAE was selected for final testing.

### Model Evaluation

The selected model showed the following results on the test dataset:

| Metric | ANN B |
|---|---:|
| MAE | 51.89 |
| MSE | 4,315.14 |
| RMSE | 65.69 |
| R² | 0.934 |

A simple baseline model based on the median target value was also used for comparison.

The results show that the neural network performs better than the baseline on this synthetic dataset.

*Important: These metrics describe model performance on generated data. They do not prove the same level of accuracy on real IT projects.*

## Project Structure

```text
it-project-effort-prediction/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── README.md
│   └── project_resource_planning_synthetic.csv
│
├── src/
│   ├── generate_data.py
│   └── train.py
│
└── artifacts/
    ├── best_model.joblib
    ├── feature_order.joblib
    ├── test_metrics.csv
    └── validation_selection.json
```

### Main Files

- `app.py` – Streamlit web application for entering project parameters and getting predictions.
- `src/generate_data.py` – creates the synthetic dataset.
- `src/train.py` – prepares the data, trains the models, compares their results, and saves the selected model.
- `data/` – contains the dataset and its description.
- `artifacts/` – contains the trained model and evaluation results.
- `requirements.txt` – lists the Python libraries needed to run the project.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/julllyum/it-project-effort-prediction.git
cd it-project-effort-prediction
```

Replace `julllyum` with your GitHub username.

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it:

**macOS / Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser. You can enter project parameters and get an estimated effort in person-hours.

## Technologies

- **Python** – main programming language
- **Pandas** – data processing
- **NumPy** – numerical operations
- **Scikit-learn** – machine learning and model evaluation
- **Streamlit** – web application
- **Joblib** – model storage

## Future Improvements

Possible next steps for the project:

- Test the model on real project data.
- Add more project parameters.
- Compare ANN with other regression algorithms.
- Improve model accuracy and stability.
- Add visual reports for project managers.
- Develop additional tools for project resource planning.

## Project UI

<img width="1470" height="800" alt="Снимок экрана 2026-12-07 в 22 52 42" src="https://github.com/user-attachments/assets/31bd71f3-064d-4514-b1e9-22655e1b0a34" />
<img width="1470" height="800" alt="Снимок экрана 2026-12-07 в 22 54 40" src="https://github.com/user-attachments/assets/028bde33-3b5d-472a-b354-ffab10178185" />


## Author

Julia Smirnova

Created as an educational project focused on machine learning and IT project management.
