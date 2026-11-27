# AI-Based Network Intrusion Detection System

An AI-powered Network Intrusion Detection System (NIDS) that uses Machine Learning to identify normal and suspicious network traffic.

## Project Overview

This project aims to demonstrate how Machine Learning can be applied to network security by detecting potentially suspicious network activities.

It uses a Random Forest Classifier to classify network traffic and provides a Streamlit-based dashboard for monitoring detection results and model performance.

## Key Features

- Normal and suspicious network traffic detection
- Machine Learning-based classification
- Model performance dashboard
- Accuracy, Precision, Recall, and F1-Score evaluation
- Confusion Matrix visualization
- Network traffic statistics
- Attack detection history

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Machine Learning | Network traffic classification |
| Random Forest | Classification algorithm |
| Scikit-learn | Machine Learning implementation |
| Pandas | Data processing |
| Streamlit | Interactive dashboard |

## Machine Learning Algorithm

**Random Forest Classifier**

The project uses a Random Forest Classifier to distinguish between normal and suspicious network traffic.

## Dataset

A small sample network traffic dataset is included for demonstration and testing purposes.

Dataset location: `dataset/network_data.csv`

## Project Structure

```text
AI-Network-Intrusion-Detection/
│
├── dataset/
│   └── network_data.csv
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/jannaterumman24-creator/AI-Network-Intrusion-Detection.git
```

### 2. Navigate to the Project Directory

```bash
cd AI-Network-Intrusion-Detection
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the Machine Learning Model

```bash
python main.py
```

### 5. Run the Application

```bash
python -m streamlit run app.py
```

## Project Objectives

- Explore the application of Artificial Intelligence in cybersecurity.
- Demonstrate Machine Learning-based network intrusion detection.
- Evaluate classification performance using standard metrics.
- Develop an interactive dashboard for network traffic analysis.

## Author

**Jannate Rumman**

GitHub: [@jannaterumman24-creator](https://github.com/jannaterumman24-creator)

## Disclaimer

This project is developed for educational and demonstration purposes. The included sample dataset is intended for experimentation and does not represent a production-ready intrusion detection system.

