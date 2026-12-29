# Foundation Model-Based Synthetic Data Generation for Cybersecurity IDS

## Project Overview
This project uses Generative AI to generate synthetic cybersecurity data and evaluates its impact on intrusion detection.

## Features
- Interactive Streamlit dashboard
- Dataset preprocessing
- Synthetic data generation
- Random Forest model training
- Intrusion detection
- Performance evaluation

## Technologies
- Python 3.11
- Streamlit
- DistilGPT-2
- GReaT
- PyTorch
- Scikit-learn
- Pandas
- NumPy

## Dataset
CICIDS2017 Cybersecurity Dataset.
Download and extract the CSV files into dataset/raw/.

## Installation
pip install -r requirements.txt

## Run Project
python -m streamlit run app.py

## Results
- Real Data Accuracy: 98.77%
- Real + Synthetic Data Accuracy: 98.76%

Synthetic data augmentation did not improve accuracy in the current experiment.

## Academic Project
Final Year B.Tech Computer Science and Engineering Project.
