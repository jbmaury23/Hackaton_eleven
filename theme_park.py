import pandas as pd 
pd.set_option('display.max_columns', None)  # Afficher toutes les colonnes
train_path = 'C:/Users/jbmau/Documents/Jean-Baptiste/000Ponts/2A/0__IMI/Hackaton/waiting_times_train.csv'
train_set = pd.read_csv(train_path)
print(train_set.head())

from pathlib import Path 

from sklearn.model_selection import train_test_split

import torch
from torch import nn 


# --- DATA PROCESSING ---------

pd.set_option('display.max_columns', None)

path = Path("/Users/antoinechosson/Desktop/hackathon_eleven/hackathon_data/waiting_times_train.csv")
df = pd.read_csv(path)

# dropping columns with too much missing data 
miss_pct = df.isna().mean().sort_values(ascending=False)
df = df.drop(columns = ["TIME_TO_PARADE_2"])

# create a dataframe of target value and removing it from the features 
y = df["WAIT_TIME_IN_2H"]
df = df.drop(columns = ["WAIT_TIME_IN_2H"])

# managing date and time 
df["DATETIME"] = pd.to_datetime(df["DATETIME"])
df["DATETIME"] = df["DATETIME"].astype('int64')

# Turning attraction name (str) into a label 0,1,2

df["ENTITY_DESCRIPTION_SHORT"] = df["ENTITY_DESCRIPTION_SHORT"].astype("category").cat.codes 

# Filling in missing NaN time to parade 1 and time to night show by the average times in the column 

mean_time_to_parade1 = df["TIME_TO_PARADE_1"].mean(numeric_only=True)
mean_time_to_night_show = df["TIME_TO_NIGHT_SHOW"].mean(numeric_only=True)
df = df.fillna({"TIME_TO_PARADE_1":mean_time_to_parade1 , "TIME_TO_NIGHT_SHOW": mean_time_to_night_show})

# Split data into training and test set 
X_train, y_train, X_test, y_test = train_test_split(df,y, test_size = 0.2, random_state=42)

# --- Accuracy function to monitor progress --- 

def accuracy(y_pred, y_true):
    # average of 

# --- MODEL ---------------

    class ThemeParkModel(nn.Module):
        def __init__(self, input_features, output_features, hidden_units=8):
            super().__init__()
            self.linear_layer_stack = nn.Sequential(
                nn.Linear(in_features=input_features, out_features=hidden_units),
                nn.ReLU(), 
                nn.Linear(in_features=hidden_units, out_features=hidden_units),
                nn.ReLU(), 
                nn.Linear(in_features=hidden_units, out_features=output_features),)
        
        def forward(self,x):
            return self.linear_layer_stack(x)
