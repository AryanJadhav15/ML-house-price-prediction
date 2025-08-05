import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error

# 1. Load the dataset
data = pd.read_csv("housing_data.csv")

# 2. Create Stratified Train set
data["median_income_category"] = pd.cut(data["median_income"],
                                        bins=[0,1.5,3,4.5,6,7.5,np.inf],
                                        labels=[1,2,3,4,5,6])
splitter = StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)
for train_idx,test_idx in splitter.split(data,data["median_income_category"]):
    training_set = data.iloc[train_idx].drop("median_income_category",axis=1)
    testing_set = data.iloc[test_idx].drop("median_income_category",axis=1)

# 3. Working on the Training set
df =  training_set.copy()
house_features = df.drop("median_house_value",axis=1)
house_label = df["median_house_value"]

# 4. List numerical and categorical columns
numerical_attributes = house_features.drop("ocean_proximity",axis=1).columns.tolist()
categorical_attributes = ["ocean_proximity"]

# 5. Create Pipeline :-

# Pipeline for numerical columns
num_pipline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaling", StandardScaler())
])

# Pipeline for categorical columns
cat_pipeline = Pipeline([
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Pipeline for full data using Columntransformer
pipeline = ColumnTransformer([
    ("num" , num_pipline , numerical_attributes),
    ("cat", cat_pipeline , categorical_attributes)
])

prepared_data = pipeline.fit_transform(df)

# 6. Selecting Model for training

# Using Linear Regression
linear_reg = LinearRegression()
linear_reg.fit(prepared_data,house_label)
linear_pred = linear_reg.predict(prepared_data)
linear_rmse = root_mean_squared_error(linear_pred,house_label)
linear_cross_val = - cross_val_score(linear_reg,prepared_data,house_label,scoring="neg_root_mean_squared_error",cv=10)
print(f"\nThe RMSE using Linear Regression is {linear_rmse}")
print(f"The mean of Cross Validation RMSE for Linear Regression is {linear_cross_val.mean()}\n")

# Using DecisionTreeRegressor
decision_reg = DecisionTreeRegressor()
decision_reg.fit(prepared_data,house_label)
decision_pred =decision_reg.predict(prepared_data)
decision_rmse = root_mean_squared_error(decision_pred,house_label)
decision_cross_val = - cross_val_score(decision_reg,prepared_data,house_label,scoring="neg_root_mean_squared_error",cv=10)
print(f"The RMSE using DecisionTreeRegressor is {decision_rmse}")
print(f"The mean of Cross Validation RMSE for DecisionTreeRegressor is {decision_cross_val.mean()}\n")


# Using RandomForestRegressor
random_reg = RandomForestRegressor()
random_reg.fit(prepared_data,house_label)
random_pred = random_reg.predict(prepared_data)
random_rmse = root_mean_squared_error(random_pred,house_label)
random_cross_val = - cross_val_score(random_reg,prepared_data,house_label,scoring="neg_root_mean_squared_error",cv=10)
print(f"The RMSE using RandomForestRegressor is {random_rmse} ")
print(f"The mean of Cross Validation RMSE for RandomForestRegressor is {random_cross_val.mean()}\n")
