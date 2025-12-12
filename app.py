import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pickle

# =========================================================
#  Load Encoders & Scaler
# =========================================================
with open("gender_encoder.pkl", "rb") as f:
    gender_encoder = pickle.load(f)

with open("smoke_encoder.pkl", "rb") as f:
    smoke_encoder = pickle.load(f)

with open("scaler (1).pkl", "rb") as f:
    scaler = pickle.load(f)

# =========================================================
#  Model Architecture
# =========================================================
class DiabetesNN(nn.Module):
    def __init__(self):
        super(DiabetesNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

# =========================================================
#  Load Model
# =========================================================
model = DiabetesNN()
model.load_state_dict(torch.load("best_model.pth", map_location="cpu"))
model.eval()

# =========================================================
#  UI Styling
# =========================================================
st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="centered")

st.markdown("""
    <style>
        .main {
            background-color: #0d0d0d;
            padding: 20px;
        }
        .title {
            font-size: 40px;
            color: #4fc3f7;
            text-align: center;
            font-weight: bold;
        }
        .subtitle {
            text-align: center;
            color: #cccccc;
            font-size: 18px;
            margin-bottom: 20px;
        }
        .card {
            background: rgba(255,255,255,0.05);
            padding: 25px;
            border-radius: 15px;
            box-shadow: 0px 4px 20px rgba(255,255,255,0.1);
        }
    </style>
""", unsafe_allow_html=True)

# =========================================================
#  PAGE HEADER
# =========================================================
st.markdown("<div class='title'>🩺 Early Diabetes Prediction</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>AI-powered health risk assessment</div>", unsafe_allow_html=True)

# =========================================================
#  INPUT FORM CARD
# =========================================================
st.markdown("<div class='card'>", unsafe_allow_html=True)

st.markdown("### Patient Information Form")

gender = st.selectbox("Gender", gender_encoder.classes_)
age = st.slider("Age", 18, 90, 40)
hypertension = st.selectbox("Hypertension (0 = No, 1 = Yes)", [0, 1])
heart_disease = st.selectbox("Heart Disease (0 = No, 1 = Yes)", [0, 1])
smoking_history = st.selectbox("Smoking History", smoke_encoder.classes_)
bmi = st.slider("BMI", 10.0, 50.0, 25.0)
hba1c = st.slider("HbA1c Level", 3.0, 12.0, 5.8)
glucose = st.slider("Blood Glucose Level", 50, 300, 110)

st.markdown("</div>", unsafe_allow_html=True)

# Encode categorical
gender_val = gender_encoder.transform([gender])[0]
smoke_val = smoke_encoder.transform([smoking_history])[0]

input_data = np.array([[gender_val, age, hypertension, heart_disease,
                        smoke_val, bmi, hba1c, glucose]])

# =========================================================
#  PREDICT BUTTON
# =========================================================
st.markdown("<br>", unsafe_allow_html=True)

predict_btn = st.button("🔮 Predict Diabetes Risk", use_container_width=True)

# =========================================================
#  PREDICTION RESULT
# =========================================================
if predict_btn:

    with st.spinner("Analyzing patient data..."):
        scaled_input = scaler.transform(input_data)
        tensor_input = torch.tensor(scaled_input, dtype=torch.float32)

        with torch.no_grad():
            prob = model(tensor_input).item()
            pred = 1 if prob > 0.5 else 0

    st.markdown("<br>", unsafe_allow_html=True)

    if pred == 1:
        st.error(f"""
        ### ⚠️ High Risk of Diabetes  
        **Probability: {prob:.2f}**  
        🩺 Immediate medical consultation recommended.
        """)
    else:
        st.success(f"""
        ### 😊 No Diabetes Detected  
        **Probability: {prob:.2f}**  
        👍 Maintain healthy lifestyle and stay safe!
        """)

