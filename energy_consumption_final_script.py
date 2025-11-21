#!/usr/bin/env python
# coding: utf-8

# # Predicting Monthly Energy Consumption - ML Project

# In[11]:


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score 
from sklearn.metrics import root_mean_squared_error
from sklearn.impute import SimpleImputer


# In[12]:


df = pd.read_csv("energy_consumption_dataset.csv")
df.head()


# In[13]:


df = df[df['Area_sqm'] > 0]
df = df.dropna(subset=['Monthly_Consumption_kWh'])
df['Occupants'] = df['Occupants'].fillna(df['Occupants'].median())
df['Appliance_Efficiency'] = df['Appliance_Efficiency'].fillna(df['Appliance_Efficiency'].median())
rating_map = {'A': 7, 'B': 6, 'C': 5, 'D': 4, 'E': 3, 'F': 2, 'G': 1}
df['Energy_Efficiency_Rating_Num'] = df['Energy_Efficiency_Rating'].map(rating_map)


# In[14]:


plt.figure(figsize=(10,6))
sns.histplot(df['Monthly_Consumption_kWh'], bins=50, kde=True)
plt.title("Distribution of Monthly Electricity Consumption")
plt.xlabel("kWh")
plt.ylabel("Frequency")
plt.show()


# In[15]:


plt.figure(figsize=(12,8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()


# In[16]:


X = df.drop(columns=["Monthly_Consumption_kWh", "Monthly_Cost", "Home_ID", "Energy_Efficiency_Rating"])
y = df["Monthly_Consumption_kWh"]

numeric_features = ["Avg_Daily_Temp", "Area_sqm", "Occupants", "Appliance_Efficiency", "Energy_Efficiency_Rating_Num"]
categorical_features = ["State", "City", "Month", "Has_Solar_Panels", "Has_Battery_Storage"]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("onehot", OneHotEncoder(drop="first"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# In[17]:


ridge = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RidgeCV(alphas=np.logspace(-3, 3, 7), cv=5))
])
ridge.fit(X_train, y_train)
y_pred_ridge = ridge.predict(X_test)
rmse_ridge = root_mean_squared_error(y_test, y_pred_ridge)
r2_ridge = r2_score(y_test, y_pred_ridge)
ridge_alpha = ridge.named_steps['regressor'].alpha_


# In[18]:


from sklearn.metrics import root_mean_squared_error

linreg = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", LinearRegression())])
linreg.fit(X_train, y_train)
y_pred_lr = linreg.predict(X_test)
rmse_lr = root_mean_squared_error(y_test, y_pred_lr)
r2_lr = r2_score(y_test, y_pred_lr)


# In[19]:


lasso = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LassoCV(alphas=np.logspace(-3, 3, 100), cv=5, max_iter=10000))
])
lasso.fit(X_train, y_train)
y_pred_lasso = lasso.predict(X_test)
rmse_lasso = root_mean_squared_error(y_test, y_pred_lasso)
r2_lasso = r2_score(y_test, y_pred_lasso)
lasso_alpha = lasso.named_steps['regressor'].alpha_


# In[20]:


print("Linear Regression:\nRMSE:", rmse_lr, " | R²:", r2_lr)
print("Ridge Regression:\nRMSE:", rmse_ridge, " | R²:", r2_ridge, " | Alpha:", ridge_alpha)
print("Lasso Regression:\nRMSE:", rmse_lasso, " | R²:", r2_lasso, " | Alpha:", lasso_alpha)


# In[ ]:




