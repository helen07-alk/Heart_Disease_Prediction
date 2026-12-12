
import streamlit as st
import torch
import torch.nn as nn
import pennylane as qml
import numpy as np
import joblib
import json
import os

# ---------------------------------
# 1. Project paths
# ---------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "heart_disease_models")

MODEL_PATH = os.path.join(MODEL_DIR, "quantum_models.pth")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")
FEATURE_PATH = os.path.join(MODEL_DIR, "features.json")

# ---------------------------------
# 2. Quantum circuit
# ---------------------------------

n_qubits = 4
n_layers = 2

dev = qml.device("default.qubit", wires=n_qubits)


@qml.qnode(dev, interface="torch")
def circuit(inputs, weights):

    qml.AngleEmbedding(
        inputs,
        wires=range(n_qubits),
        rotation="Y"
    )

    qml.StronglyEntanglingLayers(
        weights,
        wires=range(n_qubits)
    )

    return tuple(
        qml.expval(qml.PauliZ(i))
        for i in range(n_qubits)
    )


weight_shapes = {
    "weights": (n_layers, n_qubits, 3)
}

quantum_layer = qml.qnn.TorchLayer(
    circuit,
    weight_shapes
)

# ---------------------------------
# 3. Original trained model architecture
# ---------------------------------

class ImprovedHybridModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.qlayer = quantum_layer
        self.linear = nn.Linear(4, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        q = self.qlayer(x)

        q = q.squeeze(-1).transpose(0, 1)

        output = self.linear(q)

        return self.sigmoid(output)


# ---------------------------------
# 4. Load trained model and scaler
# ---------------------------------

@st.cache_resource
def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model = ImprovedHybridModel()

    model.load_state_dict(
        checkpoint["improved_model_state_dict"]
    )

    model.eval()

    scaler = joblib.load(SCALER_PATH)

    with open(FEATURE_PATH, "r") as f:
        features = json.load(f)

    return model, scaler, features


# ---------------------------------
# 5. Streamlit application
# ---------------------------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# Professional page styling
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #eaf4ff, #f8fbff);
    }

    .block-container {
        max-width: 1000px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1 {
        color: #123c69;
        text-align: center;
        font-weight: 800;
    }

    h2, h3 {
        color: #164e80;
    }

    div.stButton > button {
        background-color: #1565c0;
        color: white;
        border-radius: 10px;
        border: none;
        padding: 10px 24px;
        font-weight: bold;
    }

    div.stButton > button:hover {
        background-color: #0d47a1;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

st.title("❤️ Heart Disease Prediction System")

st.write(
    "Hybrid Quantum Machine Learning "
    "Based Prediction Application"
)

st.info(
    "Enter the four required health measurements "
    "to generate an educational model prediction."
)

# Check model files

if not all(os.path.exists(p) for p in [
    MODEL_PATH,
    SCALER_PATH,
    FEATURE_PATH
]):
    st.error(
        "Model files are missing. "
        "Please check the heart_disease_models folder."
    )
    st.stop()

try:
    model, scaler, features = load_model()

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# ---------------------------------
# 6. User input
# ---------------------------------

st.subheader("Enter Patient Information")

age = st.number_input(
    "Age (years)",
    min_value=1,
    max_value=120,
    value=45
)

trestbps = st.number_input(
    "Resting Blood Pressure (mm Hg)",
    min_value=50,
    max_value=250,
    value=120
)

chol = st.number_input(
    "Serum Cholesterol (mg/dl)",
    min_value=50,
    max_value=700,
    value=200
)

thalach = st.number_input(
    "Maximum Heart Rate",
    min_value=40,
    max_value=250,
    value=150
)



# ---------------------------------
# 7. Prediction - Professional Result Display
# ---------------------------------

st.divider()

st.subheader("Generate Prediction")

if st.button("Predict Heart Disease", type="primary", use_container_width=True):

    try:
        input_data = np.array([[
            age,
            trestbps,
            chol,
            thalach
        ]], dtype=np.float64)

        # Apply the original trained scaler
        scaled_data = scaler.transform(input_data)

        input_tensor = torch.tensor(
            scaled_data,
            dtype=torch.float32
        )

        model.eval()

        with torch.no_grad():
            prediction = model(input_tensor)

        probability = prediction.item()

        st.divider()

        with st.container(border=True):

            st.markdown("### Prediction Result")

            st.metric(
                label="Model Estimated Probability",
                value=f"{probability * 100:.2f}%"
            )

            st.progress(float(probability))

            if probability >= 0.5:

                st.warning(
                    "Model Output: Positive Class"
                )

            else:

                st.success(
                    "Model Output: Negative Class"
                )

            st.caption(
                "The displayed probability is the model's "
                "estimated output for the positive class."
            )

        st.markdown("### Patient Information")

        col1, col2 = st.columns(2)

        with col1:
            st.write(f"**Age:** {age} years")
            st.write(f"**Blood Pressure:** {trestbps} mm Hg")

        with col2:
            st.write(f"**Cholesterol:** {chol} mg/dl")
            st.write(f"**Maximum Heart Rate:** {thalach}")

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# ---------------------------------
# 8. Disclaimer
# ---------------------------------

st.divider()

st.caption(
    "Educational machine-learning prototype only. "
    "This prediction is not a medical diagnosis "
    "and must not replace professional medical advice."
)

# ---------------------------------
# 9. About the Project
# ---------------------------------

st.divider()

with st.expander("About This Project", expanded=True):

    st.markdown("""
    ### Heart Disease Prediction System

    This project demonstrates a Hybrid Quantum
    Machine Learning approach for educational
    heart disease prediction.

    **Input Features:**
    - Age
    - Resting Blood Pressure
    - Serum Cholesterol
    - Maximum Heart Rate

    **Technologies Used:**
    - Python
    - Streamlit
    - PyTorch
    - PennyLane
    - NumPy
    - Scikit-learn

    **Model:** Hybrid Quantum-Classical Machine Learning
    """)

