# Machine Learning-Based Water Quality Monitoring and Contamination Prediction

A Streamlit-based machine-learning dashboard that predicts whether a water sample is safe or contaminated.

## Features

- Manual water-quality analysis
- Safe or contaminated prediction
- Contamination probability
- Parameter compliance status
- Batch CSV prediction
- Model-performance visualisation
- Dataset preview and downloads

## Input Parameters

- pH
- Turbidity
- Total Dissolved Solids
- Temperature
- Dissolved Oxygen
- Conductivity
- Nitrate
- Hardness
- Coliform Bacteria

## Machine-Learning Algorithm

Random Forest Classifier

## Run Locally

```bash
python train_model.py
python -m streamlit run app.py