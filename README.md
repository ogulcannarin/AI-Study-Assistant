# 🧠 DeepLearnAI Study Assistant

![Deep Learning](https://img.shields.io/badge/Deep_Learning-TensorFlow-orange?style=flat-square&logo=tensorflow)
![Python](https://img.shields.io/badge/Language-Python-blue?style=flat-square&logo=python)
![Keras](https://img.shields.io/badge/Library-Keras-red?style=flat-square&logo=keras)

DeepLearnAI is a dense neural network that predicts exam scores from study habits and related factors. The project uses synthetic data to explore how a student's routine, attendance, and stress can affect a regression model's predictions.

## Dataset

The dataset contains **5,000 synthetic student records**. The simulator combines weighted features and adds normally distributed noise.

| Field | Description |
| --- | --- |
| `study_hours` | Daily study time in hours |
| `sleep_hours` | Average daily sleep in hours |
| `phone_usage` | Daily phone use in hours |
| `attendance` | Class attendance percentage |
| `stress_level` | Stress rating from 1 to 10 |
| `correct_rate` | Percentage of correct answers on practice tests or assignments |
| `previous_score` | Previous exam score |
| `score` | Target exam score |

## Model

A Keras Sequential network receives features scaled with `StandardScaler`. It uses ReLU hidden layers with 64, 128, and 64 units, 30% dropout after the second hidden layer, and one linear output for regression.

Training uses the Adam optimizer, mean squared error (MSE) as the loss, and mean absolute error (MAE) as the evaluation metric. The validation split is 20%. Early stopping uses `patience=10` and `restore_best_weights=True`.

## Run the notebook

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow
jupyter notebook ogrenci_tahmn.ipynb
```

Run the cells in order to generate `student_dataset.csv`, explore the data through histograms and a correlation heatmap, train the model, and compare training and validation loss. The notebook uses MAE to assess error on the synthetic dataset.

> “Success depends on how and under what conditions you study, as well as how much you study.”
