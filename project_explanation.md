# Sales Prediction Analysis Program - Project Explanation

## Introduction

The Sales Prediction Analysis Program is a machine learning project designed to predict product sales based on different advertising and marketing factors. The project demonstrates how data analytics and machine learning can help businesses make better marketing decisions.

---

# Project Workflow

## 1. Importing Libraries

The project begins by importing required Python libraries such as:
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

These libraries are used for:
- Data handling
- Numerical operations
- Visualization
- Machine learning

---

## 2. Dataset Generation

A synthetic dataset is created using NumPy.

The dataset contains:
- TV Advertising Budget
- Radio Advertising Budget
- Social Media Advertising Budget
- Discount Percentage
- Sales (Target Variable)

The sales values are generated using mathematical relationships combined with random noise to simulate real-world business data.

---

## 3. Exploratory Data Analysis (EDA)

EDA is performed to understand patterns in the dataset.

The project visualizes:
- TV Advertising vs Sales
- Radio Advertising vs Sales
- Sales Distribution

Visualization helps identify trends and relationships between variables.

---

## 4. Data Preprocessing

The dataset is divided into:
- Features (X)
- Target Variable (y)

Then the dataset is split into:
- Training Data (80%)
- Testing Data (20%)

This allows the model to learn from training data and evaluate performance on unseen data.

---

## 5. Machine Learning Model Training

The project uses the **Linear Regression** algorithm.

Linear Regression helps predict continuous values by finding relationships between input variables and the target variable.

The model is trained using:
```python
model.fit(X_train, y_train)