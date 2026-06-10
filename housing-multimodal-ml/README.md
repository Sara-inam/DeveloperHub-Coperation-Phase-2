# 🏠 Multimodal Housing Price Prediction

## Overview
This project predicts house prices using both:
- House images (CNN)
- Tabular features (bedrooms, bathrooms, sqft, location score)

## Tech Stack
- PyTorch
- FastAPI
- HTML/CSS/JS
- ResNet18 CNN

## Features
- Multimodal learning
- Feature fusion
- Regression model
- Real-time API prediction

## Run Backend
pip install -r requirements.txt
uvicorn main:app --reload

## Run Frontend
Open index.html in browser

## Output
Predicted house price based on image + features