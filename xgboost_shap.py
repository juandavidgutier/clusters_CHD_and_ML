#import libraries
import numpy as np
import shap
import pandas as pd
import seaborn as sns
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import auc, precision_recall_curve, f1_score, accuracy_score, precision_score, recall_score, classification_report, roc_auc_score, confusion_matrix
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import random
from sklearn.model_selection import GridSearchCV

#%%#

#import dataset
df = pd.read_csv('D:/dataset.csv')
df = df.drop(df.columns[[0, 1, 2, 18]], axis=1)
df = df.dropna()

X = df.drop(columns=["response"])
y = df[['response']]

#matrix_correlation
matrix_correlation = X.corr()
mask = np.triu(np.ones_like(matrix_correlation, dtype=bool))
plt.figure(figsize=(12, 8))
sns.heatmap(
    matrix_correlation,
    mask=mask,  
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    linewidths=0.5,
    vmin=-1, 
    vmax=1    
)
plt.title('Correlation matrix')
plt.show()

#exclude colineal variables
X = X.drop(X.columns[[10, 11]], axis=1)

names_X = list(X.columns.values.tolist())

#scale 0 to 1
Xscaler = MinMaxScaler(feature_range=(0, 1)) # scale so that all the X data will range from 0 to 1
Xscaler.fit(X)
X = Xscaler.transform(X)

#train_test_split 
x_train,x_test,y_train,y_test = train_test_split(X,y,test_size=0.2, random_state=0)

#%%#
# Seed
random.seed(123)

# Data as DMatrix
dtrain = xgb.DMatrix(x_train, label=y_train)
dtest = xgb.DMatrix(x_test)

# Hyperparameters
param_grid = {
    'max_depth': [3, 6, 9],  
    'eta': [0.01, 0.1, 0.3],  
    'learning_rate': [0.001, 0.01, 0.1],  
    'subsample': [0.8, 1.0],  
    'colsample_bytree': [0.8, 1.0],  
    'objective': ['binary:logistic'],  
    'eval_metric': ['aucpr'],
}

# XGBoost model
xgb_model = xgb.XGBClassifier(random_state=123)

# Search of hyperparameters with GridSearchCV
grid_search = GridSearchCV(
    estimator=xgb_model,
    param_grid=param_grid,
    scoring='roc_auc',  
    cv=10,  
    n_jobs=-1,  
    verbose=1,
)

# Adjust the models
grid_search.fit(x_train, y_train)

# Best hyperparámetros
best_params = grid_search.best_params_
print("Best hyperparámetros:", best_params)

# Training the final model
xg = xgb.train(best_params, dtrain, num_boost_round=500)

# Prediction
y_pred = xg.predict(dtest)


# Probabilidades to 1 or 0
y_pred_binary = [1 if p >= 0.5 else 0 for p in y_pred]

# Performance metrics
conf_matrix = confusion_matrix(y_test, y_pred_binary)
print("Confusion matrix:")
print(conf_matrix)

precision = precision_score(y_test, y_pred_binary)
print('Precision: %f' % precision)

recall = recall_score(y_test, y_pred_binary)
print('Recall: %f' % recall)

f1 = f1_score(y_test, y_pred_binary)
print('F1 score: %f' % f1)

accuracy = accuracy_score(y_test, y_pred_binary)
print('Accuracy: %f' % accuracy)

precision, recall, thresholds = precision_recall_curve(y_test, y_pred)
auc_precision_recall = auc(recall, precision)
print("AUC precisión-recall:", auc_precision_recall)

roc_auc = roc_auc_score(y_test, y_pred)
print('AUC-ROC: %f' % roc_auc)



#%%#
#shap values

#select subset for shap
x_sel = x_train

# explain the model's predictions using SHAP
explainer = shap.TreeExplainer(xg)
shap_values = explainer.shap_values(x_sel)

# summarize the effects of all the features
shap.summary_plot(shap_values, x_sel, names_X)

# create a dependence plot 
shap.dependence_plot("rank(0)", shap_values, x_sel, names_X, x_jitter=1, dot_size=2.5)
shap.dependence_plot("rank(1)", shap_values, x_sel, names_X, x_jitter=1, dot_size=2.5)
shap.dependence_plot("rank(2)", shap_values, x_sel, names_X, x_jitter=1, dot_size=2.5)
shap.dependence_plot("rank(3)", shap_values, x_sel, names_X, x_jitter=1, dot_size=2.5)
shap.dependence_plot("rank(4)", shap_values, x_sel, names_X, x_jitter=1, dot_size=2.5)
shap.dependence_plot("rank(5)", shap_values, x_sel, names_X, x_jitter=1, dot_size=2.5)
