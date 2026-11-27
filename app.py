
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="AI Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# =====================================
# SESSION STATE
# =====================================

if "history" not in st.session_state:
    st.session_state.history = []

# =====================================
# LOAD MODEL
# =====================================

model_path = BASE_DIR / "intrusion_detection_model.pkl"
metrics_path = BASE_DIR / "model_metrics.pkl"
dataset_path = BASE_DIR / "dataset" / "network_data.csv"

if not model_path.exists():
    model_path = BASE_DIR / "models" / "intrusion_detection_model.pkl"

if not model_path.exists():
    st.error("Model file not found! Please train the model first.")
    st.stop()

model = joblib.load(model_path)

# =====================================
# HEADER
# =====================================

st.title("🛡️ AI Network Intrusion Detection System")

st.subheader("Machine Learning Based Network Attack Detection")

st.write(
    "Monitor network traffic and detect suspicious activities "
    "using a Random Forest machine learning model."
)

st.divider()

# =====================================
# LOAD MODEL METRICS
# =====================================

st.header("📊 Model Performance Dashboard")

if metrics_path.exists():

    metrics = joblib.load(metrics_path)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Precision",
            f"{metrics['precision'] * 100:.2f}%"
        )

    with col3:
        st.metric(
            "Recall",
            f"{metrics['recall'] * 100:.2f}%"
        )

    with col4:
        st.metric(
            "F1-Score",
            f"{metrics['f1_score'] * 100:.2f}%"
        )

    # Confusion Matrix
    st.subheader("Confusion Matrix")

    cm = pd.DataFrame(
        metrics["confusion_matrix"],
        index=["Actual Normal", "Actual Attack"],
        columns=["Predicted Normal", "Predicted Attack"]
    )

    st.dataframe(cm, use_container_width=True)

else:
    st.warning(
        "Model metrics not found. Please run py main.py first."
    )

# =====================================
# MODEL INFORMATION
# =====================================

st.divider()

st.subheader("🤖 Model Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Type", "Random Forest")

with col2:
    st.metric("Input Features", len(model.feature_names_in_))

with col3:
    st.metric("Status", "Active")

st.success("AI Model loaded and ready for prediction.")

# =====================================
# NETWORK TRAFFIC INPUT
# =====================================

st.divider()

st.header("🔍 Network Traffic Detection")

st.write("Enter network traffic information below.")

duration = st.number_input(
    "Duration",
    min_value=0.0,
    value=120.0
)

protocol = st.selectbox(
    "Protocol",
    ["TCP", "UDP"]
)

packets = st.number_input(
    "Packet Count",
    min_value=0,
    value=100
)

bytes_sent = st.number_input(
    "Bytes Sent",
    min_value=0,
    value=4000
)

# =====================================
# ATTACK PREDICTION
# =====================================

if st.button("🔍 Detect Attack", use_container_width=True):

    protocol_value = 0 if protocol == "TCP" else 1

    feature_values = {
        "duration": duration,
        "protocol": protocol_value,
        "packet_count": packets,
        "packets": packets,
        "bytes": bytes_sent,
        "bytes_sent": bytes_sent
    }

    try:

        columns = list(model.feature_names_in_)

        if not all(col in feature_values for col in columns):
            st.error(
                "Input features do not match the trained model."
            )
        else:

            new_data = pd.DataFrame(
                [[feature_values[col] for col in columns]],
                columns=columns
            )

            prediction = model.predict(new_data)[0]

            result_text = (
                "ATTACK" if prediction == 1
                else "NORMAL"
            )

            st.session_state.history.append({
                "Duration": duration,
                "Protocol": protocol,
                "Packets": packets,
                "Bytes Sent": bytes_sent,
                "Result": result_text
            })

            st.subheader("Detection Result")

            if prediction == 1:

                st.error("🚨 ATTACK DETECTED!")

                st.warning(
                    "Suspicious network traffic detected."
                )

            else:

                st.success("✅ NORMAL TRAFFIC!")

                st.info(
                    "Network traffic appears normal."
                )

    except Exception as e:

        st.error(f"Prediction Error: {e}")

# =====================================
# TRAFFIC STATISTICS
# =====================================

st.divider()

st.header("📈 Network Traffic Statistics")

if dataset_path.exists():

    traffic_data = pd.read_csv(dataset_path)

    counts = traffic_data["label"].astype(str).str.strip().value_counts()

    normal_count = (
        counts.get("Normal", 0) + counts.get("0", 0)
    )

    attack_count = (
        counts.get("Attack", 0) + counts.get("1", 0)
    )

    total = normal_count + attack_count

    if total > 0:

        normal_percent = normal_count / total * 100
        attack_percent = attack_count / total * 100

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Normal Traffic",
                f"{normal_percent:.1f}%"
            )

        with col2:
            st.metric(
                "Attack Traffic",
                f"{attack_percent:.1f}%"
            )

        chart_data = pd.DataFrame({
            "Traffic Type": ["Normal Traffic", "Attack Traffic"],
            "Count": [normal_count, attack_count]
        })

        st.bar_chart(
            chart_data.set_index("Traffic Type")
        )

    else:
        st.warning("No valid traffic labels found.")

else:
    st.warning("Dataset file not found.")

# =====================================
# ATTACK DETECTION HISTORY
# =====================================

st.divider()

st.header("🛡️ Attack Detection History")

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        history_df,
        use_container_width=True
    )

    st.subheader("Detection Summary")

    history_counts = history_df["Result"].value_counts()

    st.bar_chart(history_counts)

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Total Predictions",
            len(history_df)
        )

    with col2:
        st.metric(
            "Attacks Detected",
            int((history_df["Result"] == "ATTACK").sum())
        )

    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()

else:

    st.info("No detection history available yet.")

# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "AI Network Intrusion Detection System | "
    "Python & Machine Learning | Random Forest"
)
