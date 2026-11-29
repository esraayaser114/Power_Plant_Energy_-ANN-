<div align="center">

<!-- Animated hero title -->
<img src="https://readme-typing-svg.demolab.com?font=Orbitron&weight=800&size=30&duration=2600&pause=900&color=35D6E5&center=true&vCenter=true&width=850&lines=POWER+PLANT+ENERGY+PREDICTOR;AI-POWERED+ENERGY+ANALYTICS;ARTIFICIAL+NEURAL+NETWORK+%7C+REGRESSION" alt="Animated project title" />

<br/>

<img src="https://capsule-render.vercel.app/api?type=wave&color=0:071827,45:123B55,100:18B6C8&height=160&section=header&text=⚡%20POWER%20PLANT%20AI&fontSize=34&fontColor=FFFFFF&fontAlignY=55&animation=twinkling" width="100%" alt="Power Plant AI banner"/>

### Predict electrical power output with Artificial Intelligence.

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn"/>
</p>

<p>
  <img src="https://img.shields.io/badge/Task-Regression-18B6C8?style=flat-square"/>
  <img src="https://img.shields.io/badge/Model-ANN-7B61FF?style=flat-square"/>
  <img src="https://img.shields.io/badge/Status-Deployment%20Ready-20A879?style=flat-square"/>
</p>

</div>

---

## 🌌 Project Overview

**Power Plant Energy Predictor** is a Machine Learning web application that estimates the electrical power output of a **Combined Cycle Power Plant** using an Artificial Neural Network (ANN).

The application takes four environmental measurements, processes them using the **same fitted StandardScaler from training**, and returns a predicted power output in **MW**.

> Turning operating conditions into an intelligent energy prediction — one input at a time. ⚡

## ✨ What makes it cool?

| Feature | What it does |
|:--|:--|
| 🧠 ANN Prediction | Uses a trained Artificial Neural Network for regression. |
| 🎛️ Interactive Inputs | Enter the four operating conditions through a clean web interface. |
| ⚡ Instant Estimate | Predicts electrical power output in MW. |
| 📊 Model Insights | Presents the model's evaluation metrics. |
| 🧰 Consistent Preprocessing | Loads the saved scaler used during model training. |
| 🌐 Web Deployment | Built with Streamlit and ready to deploy. |

## 🔬 How the model works

<div align="center">

```mermaid
flowchart TD
    A["🌡️ Ambient Temperature (AT)"] --> E["📥 Input Features"]
    B["💨 Exhaust Vacuum (V)"] --> E
    C["🌍 Ambient Pressure (AP)"] --> E
    D["💧 Relative Humidity (RH)"] --> E
    E --> F["⚖️ StandardScaler"]
    F --> G["🧠 Trained ANN"]
    G --> H["⚡ Predicted Power Output (PE)"]
    style E fill:#123B55,color:#fff,stroke:#35D6E5
    style F fill:#164E63,color:#fff,stroke:#35D6E5
    style G fill:#312E81,color:#fff,stroke:#A78BFA
    style H fill:#065F46,color:#fff,stroke:#34D399
```

</div>

### Input features

| Feature | Description | Unit |
|:--|:--|:--|
| `AT` | Ambient Temperature | °C |
| `V` | Exhaust Vacuum | cm Hg |
| `AP` | Ambient Pressure | mbar |
| `RH` | Relative Humidity | % |

**Target:** `PE` — Electrical Power Output (MW)

## 🧠 ANN Architecture

```text
          INPUT LAYER
        4 Features (AT, V, AP, RH)
                 │
                 ▼
        ┌─────────────────┐
        │  Dense: 32      │
        │  ReLU           │
        └─────────────────┘
                 │
                 ▼
        ┌─────────────────┐
        │  Dense: 16      │
        │  ReLU           │
        └─────────────────┘
                 │
                 ▼
        ┌─────────────────┐
        │  Output: 1      │
        │  Linear         │
        └─────────────────┘
                 │
                 ▼
       Predicted Power (MW)
```

| Setting | Value |
|:--|:--|
| Model type | Artificial Neural Network |
| Hidden layers | 2 |
| Hidden neurons | 32 → 16 |
| Hidden activation | ReLU |
| Output neurons | 1 |
| Output activation | Linear |
| Optimizer | Adam |
| Loss function | Mean Squared Error (MSE) |
| Input preprocessing | StandardScaler |

## 📈 Model Performance

The following are the evaluation results recorded in the project notebook:

<div align="center">

| Metric | Result |
|:--|--:|
| **R² Score** | **93.64%** |
| **MAE** | **3.43 MW** |
| **RMSE** | **4.37 MW** |
| **MSE** | **19.06** |

</div>

- **R²:** indicates how well the model explains variation in power output.
- **MAE:** average absolute prediction error.
- **RMSE:** error metric that penalizes larger errors more strongly.
- **MSE:** mean squared prediction error.

## 🖥️ Run the app locally

### 1. Clone your repository

```bash
git clone <YOUR-GITHUB-REPOSITORY-URL>
cd <YOUR-REPOSITORY-FOLDER>
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the trained artifacts

Make sure these two files are in the same folder as `app.py`:

```text
power_plant_weights.npz
```

### 5. Launch the application

```bash
streamlit run app.py
```

Your browser will open the Power Plant Energy Predictor. 🚀

## ☁️ Deploy with Streamlit Community Cloud

1. Push the project files to a GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select **Create app**.
4. Choose your repository and branch.
5. Set the main file path to `app.py`.
6. Deploy and share your live app link!

## 📁 Project Structure

```text
Power_Plant_Deployment/
│
├── app.py                    # Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
├── .gitignore                # Ignored files
│
├── power_plant_weights.npz   # ANN weights + scaler stats (used by the app, no TensorFlow needed)
├── power_plant_ann.keras     # Original Keras model (notebook only)
└── power_plant_scaler.pkl    # Original scaler (notebook only)
```

## ⚠️ Important Notes

- Keep the feature order exactly as: `AT`, `V`, `AP`, `RH`.
- Use the scaler saved from the training notebook. **Do not fit a new scaler on user input.**
- Make sure the saved model is the selected `best_model`, not an earlier baseline model.
- Predictions outside the training data's observed feature ranges may be less reliable.
- If you retrain the network, update the saved model, scaler, and displayed evaluation metrics together.

## 🛠️ Built With

<div align="center">
  <img src="https://skillicons.dev/icons?i=python,tensorflow,sklearn,git,github" alt="Technology icons"/>
</div>

- Python
- TensorFlow / Keras
- Scikit-learn
- Pandas & NumPy
- Streamlit
- Joblib

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:071827,100:18B6C8&height=3&section=footer" width="100%" alt=""/>

### ⚡ From data to decisions. From predictions to smarter energy.

**Power Plant Energy Predictor | ANN Regression Project**

<sub>Made with Python, AI, and a little electricity. ⚡</sub>

</div>


## Deployment note

The app (`app.py`) runs on NumPy only. TensorFlow is not required to run or deploy it; it is only needed to retrain in the notebook.
