#!/usr/bin/env python
# coding: utf-8

# 
# ###  Diabetes Dataset Summary
# 
# * **Rows:** 768
# * **Columns:** 9 (8 features + 1 target)
# 
# **Features & Relation to Diabetes (Outcome):**
# 
# * **Pregnancies:** More pregnancies may increase diabetes risk due to gestational diabetes.
# * **Glucose:** High glucose levels are strongly linked to diabetes.
# * **BloodPressure:** Hypertension is a common diabetes complication.
# * **SkinThickness:** Reflects body fat; higher values may indicate obesity, a risk factor.
# * **Insulin:** Abnormal insulin levels suggest insulin resistance.
# * **BMI:** High BMI indicates overweight/obesity, a key diabetes risk.
# * **DiabetesPedigreeFunction:** Higher values mean stronger genetic predisposition.
# * **Age:** Older individuals have higher risk.
# 
# **Target Variable:**
# 
# * **Outcome:** `0` = Non-diabetic, `1` = Diabetic.
# * The features collectively help determine the likelihood of diabetes by analyzing biological, lifestyle, and genetic risk factors.
# 
# 

# In[ ]:


# Dataset 


# In[3]:


import pandas as pd
data=pd.read_csv("diabetes.csv")
data


# In[ ]:


#Statistical Summary


# In[3]:


data.describe()


# In[ ]:


# Data Information


# In[5]:


data.info


# In[ ]:


# Missing Values


# In[7]:


data.isnull().sum()


# In[ ]:


# Outliers


# In[11]:


# Dealing with outliers Using IQR (Interquartile Range)
import matplotlib.pyplot as plt
Q1 = data.quantile(0.25
Q3 = data.quantile(0.75)
IQR = Q3 - Q1

# Define lower and upper bounds
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Identify outliers using IQR
outlier_indices_iqr = data[((data < lower_bound) | (data > upper_bound)).any(axis=1)].index

print("\nIndices of outliers based on IQR:")
print(outlier_indices_iqr)

# Remove outliers using IQR
data_no_outliers_iqr = data[~((data < lower_bound) | (data > upper_bound)).any(axis=1)]
print(f"\nShape of data before removing outliers (IQR): {data.shape}")
print(f"Shape of data after removing outliers (IQR): {data_no_outliers_iqr.shape}")

# Visualize the data after removing outliers (using IQR method as an example)
plt.figure(figsize=(15, 10))
data_no_outliers_iqr.boxplot()
plt.title('Box Plot of Wine Features (after removing outliers with IQR)')
plt.xticks(rotation=90)
plt.show()


# In[ ]:


# Correlation


# In[13]:


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset (replace with your file path if needed)
df = pd.read_csv("diabetes.csv")

# Compute correlation matrix
corr = df.corr()

# Plot heatmap
plt.figure(figsize=(10,6))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)

plt.title("Correlation Heatmap of Diabetes Dataset", fontsize=14)
plt.show()


# In[ ]:


# Feature Importance


# In[15]:


import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset (replace with your file path if needed)
df = pd.read_csv("diabetes.csv")

# Separate features (X) and target (y)
X = df.drop("Outcome", axis=1)   # features
y = df["Outcome"]                # target

# Build Random Forest model
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# Get feature importance
importances = model.feature_importances_
feature_names = X.columns

# Put into DataFrame for easy viewing
feat_imp = pd.DataFrame({"Feature": feature_names, "Importance": importances})
feat_imp = feat_imp.sort_values(by="Importance", ascending=False)

print(feat_imp)

# Plot feature importance
plt.figure(figsize=(8,5))
sns.barplot(x="Importance", y="Feature", data=feat_imp, palette="viridis")
plt.title("Feature Importance from Random Forest")
plt.show()


# In[ ]:


# Boxplots


# In[13]:


import seaborn as sns
import matplotlib.pyplot as plt

# Create a figure with 2 subplots (side by side)
fig, ax = plt.subplots(1, 2, figsize=(15, 5))

# Boxplot of BMI by diabetes outcome
sns.boxplot(x='Outcome', y='BMI', data=data, ax=ax[0])
ax[0].set_title("Boxplot of BMI by Diabetes Outcome")

# Violin plot of BMI by diabetes outcome
sns.violinplot(x='Outcome', y='BMI', data=data, ax=ax[1])
ax[1].set_title("Violin Plot of BMI by Diabetes Outcome")

plt.show()


# In[ ]:


# Swarm Plot


# In[15]:


import seaborn as sns
import matplotlib.pyplot as plt

# Create a new column for BMI category
data['BMI Category'] = data['BMI'].apply(
    lambda x: 'Overweight/Obese (≥25)' if x >= 25 else 'Normal (<25)'
)

# Swarm plot of BMI by diabetes outcome
g = sns.catplot(
    x='Outcome',
    y='BMI',
    hue='BMI Category',
    kind='swarm',
    data=data,
    height=5, aspect=1.2
)

# Set title and axis labels
g.set_titles("BMI Distribution by Diabetes Outcome")
g.set_axis_labels("Diabetes Outcome (0 = No, 1 = Yes)", "BMI")

plt.show()


# In[ ]:


# Training dataset


# In[19]:


from sklearn.model_selection import train_test_split

# Features (all columns except Outcome)
X = data.drop('Outcome', axis=1)

# Labels (Outcome column)
y = data['Outcome']

# Split the dataset: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training set shape:", X_train.shape, y_train.shape)
print("Testing set shape:", X_test.shape, y_test.shape)


# In[ ]:


# KNN


# In[23]:


# Import necessary libraries
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from math import sqrt

# Step 1: Standardize the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 2: Choose an appropriate K (square root of training samples, ensure it's odd)
k_value = int(sqrt(len(X_train)))
if k_value % 2 == 0:  # Make sure K is odd to avoid ties
    k_value += 1
print("Chosen K:", k_value)

# Step 3: Initialize and train the KNN classifier
knn = KNeighborsClassifier(n_neighbors=k_value)
knn.fit(X_train_scaled, y_train)

# Step 4: Make predictions using the trained KNN model
y_pred = knn.predict(X_test_scaled)

# Step 5: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"\n Model Accuracy: {accuracy:.2f}")
print("\n Classification Report:")
print(classification_report(y_test, y_pred))


# In[ ]:


# Logistic Regression


# In[25]:


# Import necessary libraries
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Standardize the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 2: Initialize and train the Logistic Regression model
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)

# Step 3: Make predictions
y_pred = log_reg.predict(X_test_scaled)

# Step 4: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"\n Logistic Regression Model Accuracy: {accuracy:.2f}")
print("\n Classification Report:")
print(classification_report(y_test, y_pred))


# In[ ]:


# Support Vector Machine


# In[27]:


# Import necessary libraries
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Standardize the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 2: Initialize and train the SVM model
svm_model = SVC(kernel='rbf', random_state=42)  # kernel can be 'linear', 'rbf', 'poly'
svm_model.fit(X_train_scaled, y_train)

# Step 3: Make predictions
y_pred = svm_model.predict(X_test_scaled)

# Step 4: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"\n SVM Model Accuracy: {accuracy:.2f}")
print("\n Classification Report:")
print(classification_report(y_test, y_pred))


# In[ ]:


# XG Boost


# In[29]:


# Import necessary libraries
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Initialize and train the XGBoost model
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb_model.fit(X_train, y_train)  # scaling not strictly needed for XGBoost

# Step 2: Make predictions
y_pred = xgb_model.predict(X_test)

# Step 3: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"\n XGBoost Model Accuracy: {accuracy:.2f}")
print("\n Classification Report:")
print(classification_report(y_test, y_pred))


# In[ ]:


# Random Forest


# In[31]:


# Import necessary libraries
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Initialize and train the Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,   # number of trees
    max_depth=None,     # let trees expand fully
    random_state=42
)
rf_model.fit(X_train, y_train)  # scaling not strictly needed

# Step 2: Make predictions
y_pred = rf_model.predict(X_test)

# Step 3: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"\n Random Forest Model Accuracy: {accuracy:.2f}")
print("\n Classification Report:")
print(classification_report(y_test, y_pred))


# In[ ]:


# Accuracy Comparison


# In[37]:


import pandas as pd
import matplotlib.pyplot as plt

# Model results
results = {
    "KNN": {"Accuracy": 0.75},
    "Logistic Regression": {"Accuracy": 0.71},
    "SVM": {"Accuracy": 0.75},
    "XGBoost": {"Accuracy": 0.73},
    "Random Forest": {"Accuracy": 0.76}
}

# Convert to DataFrame
df_results = pd.DataFrame(results).T

# Plot Accuracy
plt.figure(figsize=(8,5))
df_results["Accuracy"].plot(kind="bar", color="skyblue", edgecolor="black")
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.xticks(rotation=30)
plt.show()


# In[ ]:


# Evaluation Metrics Comparison


# In[39]:


import pandas as pd
import matplotlib.pyplot as plt

# Model results
results = {
    "KNN": {"Precision": 0.73, "Recall": 0.69, "F1-Score": 0.70},
    "Logistic Regression": {"Precision": 0.68, "Recall": 0.67, "F1-Score": 0.67},
    "SVM": {"Precision": 0.73, "Recall": 0.72, "F1-Score": 0.72},
    "XGBoost": {"Precision": 0.71, "Recall": 0.71, "F1-Score": 0.71},
    "Random Forest": {"Precision": 0.74, "Recall": 0.72, "F1-Score": 0.73}
}

# Convert to DataFrame
df_results = pd.DataFrame(results).T

# Plot Classification Metrics
df_results.plot(kind="bar", figsize=(10,6))
plt.title("Model Classification Metrics Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=30)
plt.legend(loc="lower right")
plt.show()


# In[ ]:




