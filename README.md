# Diabetes Risk Predictor 🩺

A Streamlit web app that predicts diabetes risk using a Logistic Regression
model trained on `diabetes_dataset.csv`. Built as a class assignment
following `logistic_regression.ipynb`.

## What's in this folder

| File | Purpose |
|---|---|
| `diabetes_dataset.csv` | Training data |
| `train_model.py` | Trains the model and saves it to disk |
| `logistic_regression_model.joblib` | Trained model (already generated) |
| `diabees_scaler.joblib` | Fitted `StandardScaler` (already generated) |
| `feature_columns.joblib` | Exact column order the model expects |
| `app.py` | The Streamlit UI (input form → Predict button → result) |
| `requirements.txt` | Python packages needed |

## 1. Run it locally

```bash
# (optional) create a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# install dependencies
pip install -r requirements.txt

# (only needed if you want to retrain the model yourself)
python3 train_model.py

# launch the app
streamlit run app.py
```

This opens the app in your browser at `http://localhost:8501`. Fill in
the form, click **Predict**, and the result + probability will appear
below the form.

## 2. Push to GitHub

1. Create a new empty repository on GitHub (no README/license, since we
   already have files here) — e.g. `diabetes-predictor`.
2. In this project folder, run:

```bash
git init
git add .
git commit -m "Diabetes risk predictor: Streamlit app + logistic regression model"
git branch -M main
git remote add origin https://github.com/<your-username>/diabetes-predictor.git
git push -u origin main
```

Replace `<your-username>` with your GitHub username (and the repo name
if you called it something else).

If you get an authentication error on `git push`, GitHub no longer accepts
your account password — use a [Personal Access Token](https://github.com/settings/tokens)
as the password instead, or push via SSH.

## 3. (Optional) Deploy it for free with Streamlit Community Cloud

1. Push the repo to GitHub as above.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub.
3. Click **New app**, pick this repo, branch `main`, main file `app.py`.
4. Click **Deploy** — you'll get a public link you can share in the group
   instead of just a GitHub link.

## Notes

- The model reaches ~99% accuracy on the held-out test set (see the
  printed report when you run `train_model.py`).
- This is a student project for learning purposes — not medical advice.
