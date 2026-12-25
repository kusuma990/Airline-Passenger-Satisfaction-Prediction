# Airline-Passenger-Satisfaction-Prediction

# ✈️ Airline Passenger Satisfaction Prediction

## 1. Project Overview

Airline Passenger Satisfaction Prediction is an end-to-end Machine Learning classification project that predicts whether an airline passenger is satisfied or neutral/dissatisfied based on passenger information, travel details, flight delays, and airline service ratings.

The main objective of this project is to understand the factors that influence passenger satisfaction and develop a Machine Learning model that can predict customer satisfaction using historical airline passenger data.

The project covers the complete Machine Learning lifecycle, starting from data collection and exploratory data analysis (EDA) to model development, application development, and deployment.

**Live Application:** [Try the Airline Passenger Satisfaction Prediction App](https://huggingface.co/spaces/Kusuma990/Airline_Passenger_Satisfaction)

---

## 2. Project Objectives

- Understand airline passenger satisfaction through data analysis.
- Identify important factors influencing passenger experience.
- Clean and prepare the dataset for Machine Learning.
- Perform Exploratory Data Analysis (EDA).
- Train and compare multiple classification algorithms.
- Select and save the trained Machine Learning pipeline.
- Develop an interactive prediction application using Gradio.
- Deploy the application using Hugging Face Spaces.

---

## 3. Dataset Collection and Understanding

### Data Collection

The project uses an airline passenger satisfaction dataset containing passenger details, travel information, flight delays, service ratings, and satisfaction labels.

The dataset was imported into Python using Pandas for further analysis and preprocessing.

**Dataset source:** [https://drive.google.com/file/d/1wX8CCZhJKUEkm79PMsFigTtuLgslZbxG/view]

### Dataset Information

| Description | Details |
|---|---|
| Total Records | 129,880 |
| Total Columns | 24 |
| Input Features | 22 |
| Identifier Column | ID |
| Target Column | Satisfaction |
| Problem Type | Binary Classification |

### Understanding the Features

The dataset contains the following types of information:

**A. Passenger Information**
- Gender
- Age
- Customer Type

**B. Travel Information**
- Type of Travel
- Class
- Flight Distance

**C. Flight Delay Information**
- Departure Delay
- Arrival Delay

**D. Airline Service Ratings**
- Departure and Arrival Time Convenience
- Ease of Online Booking
- Check-in Service
- Online Boarding
- Gate Location
- On-board Service
- Seat Comfort
- Leg Room Service
- Cleanliness
- Food and Drink
- In-flight Service
- In-flight Wifi Service
- In-flight Entertainment
- Baggage Handling

**E. Target Variable**
- Satisfaction

The target variable contains two classes:
- Satisfied
- Neutral or Dissatisfied

---

## 4. Data Cleaning and Preprocessing

After collecting the dataset, the next step was to understand its quality and prepare it for analysis.

The following activities were performed:

### 4.1 Initial Data Inspection

Used Pandas functions to understand the dataset structure:

- `head()` – View the first few records.
- `shape` – Check the number of rows and columns.
- `info()` – Understand column names and data types.
- `describe()` – Generate statistical summaries.
- `isnull().sum()` – Identify missing values.
- `duplicated().sum()` – Check duplicate records.

### 4.2 Handling Missing Values

During data inspection, missing values were identified in the dataset.

- The `Arrival Delay` column contained 393 missing values.
- Missing-value handling was considered during data preparation.
- The dataset was prepared for model training using the preprocessing pipeline.

### 4.3 Data Type and Feature Inspection

Categorical and numerical columns were identified separately.

- Numerical features included Age, Flight Distance, and flight delays.
- Categorical features included Gender, Customer Type, Type of Travel, and Class.
- Service rating features represented passenger feedback on a 0–5 scale.

### 4.4 Target Variable Analysis

The distribution of the target variable was examined.

| Satisfaction Category | Records | Percentage |
|---|---:|---:|
| Neutral or Dissatisfied | 73,452 | 56.55% |
| Satisfied | 56,428 | 43.45% |
| **Total** | **129,880** | **100%** |

This analysis helped understand the distribution of the two prediction classes.

---

## 5. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand passenger behavior, service ratings, flight information, and satisfaction patterns.

Python libraries such as Pandas, Matplotlib, and Seaborn were used for data analysis and visualization.

### 5.1 Univariate Analysis

Individual features were analyzed to understand their distributions.

Examples:
- Passenger age distribution.
- Gender distribution.
- Customer type distribution.
- Distribution of travel classes.
- Distribution of satisfaction categories.

### 5.2 Bivariate Analysis

Relationships between individual features and passenger satisfaction were explored.

Examples:
- Customer Type vs Satisfaction.
- Type of Travel vs Satisfaction.
- Class vs Satisfaction.
- Age vs Satisfaction.
- Flight Distance vs Satisfaction.

### 5.3 Service Rating Analysis

Passenger service ratings were explored to understand the relationship between airline services and customer satisfaction.

The analysis included:
- Online Boarding.
- Seat Comfort.
- In-flight Entertainment.
- Food and Drink.
- Check-in Service.
- On-board Service.
- Cleanliness.
- Baggage Handling.

### 5.4 Flight Delay Analysis

Departure and arrival delays were analyzed to understand how flight delays relate to passenger experience and satisfaction.

### 5.5 Data Visualization

Visualizations were created using:

- Matplotlib
- Seaborn

These visualizations helped make patterns, distributions, and relationships easier to understand.

---

## 6. Feature Preparation for Machine Learning

After completing the initial data analysis, the dataset was prepared for classification.

The 22 input features were used to predict the `Satisfaction` target variable.

The identifier column `ID` was not used as a prediction feature.

The preprocessing pipeline was designed to prepare the input features consistently for the Machine Learning algorithms.

The preparation process included handling numerical and categorical input features in a way compatible with the selected model.

---

## 7. Model Building and Training

This project was treated as a **Supervised Machine Learning – Binary Classification** problem.

The target variable contains two possible outcomes:

1. Satisfied
2. Neutral or Dissatisfied

Multiple classification algorithms were explored and compared.

### Machine Learning Algorithms

**1. Logistic Regression**

- Used as a classification algorithm.
- Provides a baseline for comparing model performance.
- Models the relationship between input features and the target classes.

**2. Random Forest Classifier**

- Uses multiple decision trees.
- Combines predictions from individual trees.
- Can capture complex relationships between input features.

**3. HistGradientBoosting Classifier**

- Uses gradient boosting with decision trees.
- Builds trees sequentially to improve predictions.
- Can model complex patterns in structured datasets.

### Model Selection

The candidate models were compared using model evaluation results, and the selected model was retained as the final prediction pipeline.

The selected pipeline was saved using Joblib so that it could be reused in the deployment application without retraining the model every time.

---

## 8. Model Evaluation

Model evaluation is an important part of classification because it helps determine how effectively a model predicts passenger satisfaction.

The evaluation process focuses on classification performance and comparison between candidate models.

Common classification evaluation measures include:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The final model was selected based on the evaluation performed during model development.

Selected model by F1-score for Satisfied: HistGradientBoosting

Classification report:
                         precision    recall  f1-score   support

Neutral or Dissatisfied       0.96      0.98      0.97     14690
              Satisfied       0.98      0.94      0.96     11286

               accuracy                           0.97     25976
              macro avg       0.97      0.96      0.96     25976
           weighted avg       0.97      0.97      0.97     25976
---

## 9. Saving the Trained Model

After model selection, the trained preprocessing and classification pipeline was saved using Joblib.

**Saved model file:**

`airline_satisfaction_pipeline.joblib`

**Model location:**

`models/airline_satisfaction_pipeline.joblib`

Saving the complete pipeline makes it possible to reuse the same trained preprocessing and prediction steps in the application.

This avoids training the model again whenever a passenger enters new information.

---

## 10. Application Development Using Gradio

After completing model development, an interactive web application was created using Gradio.

The application allows users to enter passenger information and receive a satisfaction prediction.

### Application Features

The application accepts 22 input features, organized into passenger details, travel information, flight delays, and service ratings.

**Passenger and Travel Information**
- Gender
- Age
- Customer Type
- Type of Travel
- Class
- Flight Distance

**Flight Delay Information**
- Departure Delay
- Arrival Delay

**Service Ratings**
- Departure and Arrival Time Convenience
- Ease of Online Booking
- Check-in Service
- Online Boarding
- Gate Location
- On-board Service
- Seat Comfort
- Leg Room Service
- Cleanliness
- Food and Drink
- In-flight Service
- In-flight Wifi Service
- In-flight Entertainment
- Baggage Handling

### How the Application Works

1. The user enters passenger information.
2. The application collects the 22 input features.
3. The input values are converted into a Pandas DataFrame.
4. The saved Machine Learning pipeline is loaded using Joblib.
5. The input DataFrame is passed to the trained model.
6. The model generates a satisfaction prediction.
7. The result is displayed in the Gradio interface.

### Prediction Results

The application displays one of two results:

- **Satisfied**
- **Neutral or Dissatisfied**

---

## 11. Model Deployment Using Hugging Face Spaces

The completed application was deployed using Hugging Face Spaces with the Gradio SDK.

### Deployment Steps

1. Created a Hugging Face account.
2. Created a new Space.
3. Selected Gradio as the application SDK.
4. Selected the available ZeroGPU hardware.
5. Prepared the application files.
6. Uploaded `app.py`, `requirements.txt`, and the trained model.
7. Configured the application to launch through Gradio.
8. Committed the files and waited for the Space to build.
9. Tested the deployed application using passenger input values.

### Deployment Configuration

The Hugging Face application uses:

- Gradio
- Python
- Scikit-learn
- Pandas
- NumPy
- Joblib

The application loads the serialized model and performs predictions through the web interface.

**Live Deployment:** [Airline Passenger Satisfaction Prediction](https://huggingface.co/spaces/Kusuma990/Airline_Passenger_Satisfaction)

---

## 12. Project Folder Structure

```text
Airline-Passenger-Satisfaction/
│
├── app.py
├── requirements.txt
├── README.md
│
├── models/
│   └── airline_satisfaction_pipeline.joblib
│
└── notebooks/
    └── Airline_Passenger_Satisfaction.ipynb
```

The dataset and notebook are used during analysis and model development. The deployed application mainly requires the Gradio application, dependencies, and saved model.

---

## 13. Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning and preprocessing |
| Joblib | Model serialization |
| Gradio | Interactive web application |
| Hugging Face Spaces | Application deployment |
| Jupyter Notebook | Model development and analysis |
| VS Code | Application development |
| Git & GitHub | Version control and project hosting |

---

## 14. Challenges and Learning Outcomes

### Challenges

- Understanding and preparing a large passenger dataset.
- Identifying missing values and understanding feature types.
- Exploring relationships between service ratings and passenger satisfaction.
- Comparing different classification algorithms.
- Saving and reusing the complete trained model pipeline.
- Handling model dependencies during application deployment.
- Configuring Gradio and Hugging Face Spaces for successful deployment.

### Learning Outcomes

Through this project, I gained practical experience in:

- Working with real-world structured datasets.
- Performing data cleaning and exploratory data analysis.
- Preparing data for Machine Learning.
- Training and comparing classification models.
- Saving and loading trained ML pipelines.
- Building interactive applications using Gradio.
- Deploying Machine Learning applications using Hugging Face Spaces.
- Understanding the complete end-to-end Machine Learning workflow.

---

## 15. Future Improvements

- Perform further hyperparameter tuning.
- Improve model performance through additional experiments.
- Add feature importance visualizations.
- Display prediction confidence where supported by the model.
- Improve the application's user interface.
- Add more detailed insights into factors affecting passenger satisfaction.

---

## 16. Author

**Kusuma Kumari Bodduluri**

Computer Science and Engineering Graduate

- GitHub: [Kusuma990](https://github.com/Kusuma990)
- Hugging Face: [Airline Passenger Satisfaction App](https://huggingface.co/spaces/Kusuma990/Airline_Passenger_Satisfaction)
- Linkedin : [My_Linkedin](www.linkedin.com/in/kusuma-kumari-bodduluri)

---

⭐ If you find this project useful, feel free to explore the repository and give it a star!
