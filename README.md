# Intubation-prediction-and-SHAP

This is a piece of code to predict intubation among ICU patients using MIMIC III dataset, including three Python files, which are Data_processing_intb, Data-processing-non_intub, and ML models and SHAP separately.

In this repository, it is developed to predict whether ICU patients need to be intubated within the next hour using 10 medical variables from the last 6 hours. The training data is an open-source dataset MIMIC III. The data are trained by several ML models, including traditional transparent models (DT, and LR), black box models (RF, XGBoost, LSTM, CNN), explainable AI model (EBM). Apart from DT, the other models have an equivalent performance. RF is slightly better than other models, whose AUC is 0.94.

From the result we can see, algorithm-centered ML models are hardly to make a breakthrough in improving the performance of diagnosis predicting. Hence, in the final part of this piece of code, we are discovering the potential of various visual explanations of intubation prediction. Further experiments will be done on whether various visual explanations will affect clinicians' adoption of AI recommendations.

Pseudocode:
1. Filter the adult Patient (18<= age <=200)
2. Filter the adult ICU patient.
3. Filter the medical features. Pivot the table.
4. PROCEED to hourly alignment and 7-hour sequence extraction (7 was selected to ensure 50% of the ICU patients has 1 medical feature recording each hourly).
5. Clean data. Fill the empty, transfer the units, remove the extreme records.
6. Select the non-intubated ICU patient with a double size of Intubated patients.
7. Add the intub and non-intub patients, divide them into training data (80%), testing data (10%) and validation data (10%).
8. Process the data and test-time augmentation.
9. Using multiple ML models to train the data
10. Compare their performance using AUC, accuracy, F1 score, sensitivity and specificity.
11. Train SHAP on the optimised ML model (RF).
12. Generate traditional explainable plots, including beeswarm plot, force plot, bar chart.
13. Generate customised expplainable plots, including heatmap, and bar chart.
