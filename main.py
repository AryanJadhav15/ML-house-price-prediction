import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedShuffleSplit,cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import root_mean_squared_error

# Creating files to save the trained Model and Pipeline
MODEL_FILE = "model.joblib"
PIPELINE_FILE = "pipeline.joblib"

# functions for preprocessing the Data
def preprocess_pipeline(numerical_attributes,categorical_attributes):
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    cat_pipeline = Pipeline([
        ("encoding" , OneHotEncoder(handle_unknown="ignore"))
    ])
    
    pipeline = ColumnTransformer([
        ("num",num_pipeline,numerical_attributes),
        ("cat",cat_pipeline,categorical_attributes)
    ])

    return pipeline

# Training model for the first time
if not os.path.exists(MODEL_FILE):
    # Load the data
    data = pd.read_csv("housing_data.csv")
    
    # Adding Column for StratifiedShuffleSplit
    data["median_income_cat"] = pd.cut(data["median_income"],bins=[0,1.5,3,4.5,6,7.5,np.inf],labels=[1,2,3,4,5,6])
    
    # Splitting the Data using StratifiedShuffleSplit
    splitter = StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)
    for train_index, test_index in splitter.split(data,data["median_income_cat"]):
        training_set = data.iloc[train_index].drop("median_income_cat",axis=1)
        testing_set = data.iloc[test_index].drop(["median_income_cat"],axis=1).to_csv("test_set.csv")
    
    # Separting the features and labels
    house_features = training_set.drop("median_house_value",axis=1)
    house_label = training_set["median_house_value"].copy()
    
    # Listing the numerical and categorical attributes to preprocess using the pipeline
    num_attributes = house_features.drop("ocean_proximity",axis=1).columns.tolist()
    cat_attributes = ["ocean_proximity"]
    
    # Preprocessing the data
    pipeline = preprocess_pipeline(num_attributes,cat_attributes)
    prepared_data = pipeline.fit_transform(house_features)

    # Training the Model
    model = RandomForestRegressor(random_state=42)
    model.fit(prepared_data,house_label)
    
    # Saving the Model and Pipeline in a file in pickel format
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print("Congrats!! Model is trained")
    
# If the Model is already trained
else:
    # Inferencing the given data
    
    # Load the saved Model and Pipeline files 
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)
    
    # Load the given data and separate features and label
    input_data = pd.read_csv("test_set.csv")
    input_features = input_data.drop("median_house_value",axis=1)
    input_label = input_data["median_house_value"]
    
    # Create a processed dataframe suitable for predictions using the pipeline
    processed_input = pipeline.transform(input_features)
    
    # Send the processed data for predictions
    predictions = model.predict(processed_input)
    input_data["predicted_median_house_value"] = predictions
    
    # Save the given data with predicted values 
    input_data.to_csv("predicted.csv",index=False)
    rmse = root_mean_squared_error(predictions,input_label)
    print(f"Inference Completed\nThe RMSE is {rmse}\nResult saved in predicted.csv")
    
