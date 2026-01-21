# 🏥 Disease Prediction from Medical Data

## 📌 Project Overview
This project uses Machine Learning algorithms to predict the presence of diseases based on patient medical data.  
It applies classification models to three medical datasets:
- Heart Disease
- Diabetes
- Breast Cancer

The system trains multiple models and selects the best performing one for prediction.

---

## 🎯 Objectives
- Load and preprocess medical datasets  
- Perform exploratory data analysis (EDA)  
- Train multiple classification models  
- Evaluate models using accuracy, precision, recall, F1-score  
- Save the best trained model  
- Predict disease for new patient inputs  


---

## 📊 Datasets Used

### 1. Heart Disease Dataset  
Source: UCI / GitHub  
Target Column: `class`  
Classes:  
- 1 → Disease Present  
- 0 → No Disease  

### 2. Diabetes Dataset  
Source: Pima Indians Diabetes Dataset  
Target Column: `class`  

### 3. Breast Cancer Dataset  
Source: Wisconsin Breast Cancer Dataset  
Target Column: `class`  

---

## 🛠️ Technologies Used

- Python 3.x  
- Pandas  
- NumPy  
- Scikit-learn  
- Matplotlib  
- Seaborn  
- XGBoost  
- Joblib  


---

## 📈 Models Implemented

- Logistic Regression  
- Support Vector Machine (SVM)  
- Random Forest  
- XGBoost  

---

## 📊 Evaluation Metrics

- Accuracy  
- Precision  
- Recall  
- F1-Score  
- ROC-AUC Score  

---

## 💾 Model Saving

The best performing model is saved as:
- trained_model.pkl
- scaler.pkl


These files are later used for new predictions.

---

## 🔮 Sample Prediction

The system accepts new patient data as input and predicts:

- "Disease Detected"
- "No Disease"

---

## 📝 Conclusion

This project demonstrates how machine learning can assist in early disease detection using medical data.
Among tested models, Random Forest achieved the best accuracy on the dataset.
