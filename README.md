# 🧠 OCD Medication Prediction – Machine Learning Project  
**Predicting SSRI / SNRI / Benzodiazepine medications using clinical & demographic features**

This repository contains an end-to-end Machine Learning project built to analyze OCD patient data and predict the likely medication class prescribed to a patient.  
The project demonstrates a complete workflow including EDA, feature engineering, model building, cross-validation, hyperparameter tuning, and professional documentation.

---

## 📂 **Project Structure**

```
📁 OCD-Medication-Prediction/
│
├── ocd_patient_medication.ipynb # Main Jupyter Notebook
├── OCD Patient Dataset_ Demographics & Clinical Data.csv
├── ocd_medication_catboost_model.pkl # Saved ML Model
├── ocd_model_metadata.pkl # Metadata for preprocessing & deployment
├── app.py # Streamlit app for optional deployment
├── README.md # Project documentation
└── OCD_Project_Summary.docx # Professional Word report
```


---

## 🎯 **Project Objective**

The aim of this project is to develop a machine learning model that can help classify OCD patients into the most probable medication category:

- **SSRI**
- **SNRI**
- **Benzodiazepine**

The analysis includes:

- Exploratory Data Analysis (EDA)
- Clinical feature engineering
- Model comparison
- Class imbalance handling
- CatBoost tuning
- Cross-validation
- Deployable model pipeline (Streamlit)

---

## 📊 **Dataset Overview**

The dataset includes:

- Demographic information  
- Clinical symptoms  
- Y-BOCS scores  
- Obsessions & Compulsions  
- Comorbid conditions  
- Family history  
- Previous diagnoses  
- Final prescription class (**target variable**)  

### 🔍 **Challenges**

- Small dataset  
- Class imbalance  
- Weak separation between medication classes  
- Missing clinical variables (e.g., past medication response)

These medical constraints naturally limit accuracy.

---

## 🧩 **Feature Engineering**

Key transformations performed:

- **YBOCS_Total** = Obsessions + Compulsions  
- **Symptom Duration Grouping** (Short/Medium/Long/Very Long)  
- **Comorbidity Count** from depression & anxiety  
- Rare category grouping for stability  
- Date extraction (Diagnosis Year & Month)  
- Label normalization  

---

## 🤖 **Models Trained**

| Model | Accuracy | Macro F1 |
|-------|----------|-----------|
| Dummy Classifier | 0.345 | 0.171 |
| Logistic Regression | 0.309 | 0.304 |
| CatBoost Base | 0.381 | 0.356 |
| **CatBoost Tuned (Final Model)** | **0.399** | **0.398** |

---

## 🏆 **Why Accuracy Is Low?**

Despite advanced modelling, accuracy remains modest (~40%).  
This is expected in clinical decision-making datasets because:

- Symptom overlap across medication classes  
- Limited dataset size  
- Many influencing factors not present (side effects, doctor preference, past responses)  
- Real-world medical prescription complexity  

**Therefore, model performance is realistic and acceptable for this dataset.**

---

## 🚀 **Deployment (Optional)**

A complete **Streamlit app** (`app.py`) is included to run local predictions:

```bash
streamlit run app.py

```
---

**📝 Project Authors**

Kaushlendra Pratap Singh 

Data Analyst & Machine Learning& Data Scienist Practitioner

---

**⭐ Support the Project**

If you like this project, please ⭐ star the repository!


