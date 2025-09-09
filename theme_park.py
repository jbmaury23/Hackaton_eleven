import pandas as pd 
pd.set_option('display.max_columns', None)
from pathlib import Path 

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
from torch import nn 

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- DATA PROCESSING ---------

def data_processing(path_to_dataset, validation):
    path = Path(path_to_dataset)
    df = pd.read_csv(path)

    # dropping columns with too much missing data 
    miss_pct = df.isna().mean().sort_values(ascending=False) # Seing which column has missing values 
    df = df.drop(columns=["TIME_TO_PARADE_2"])

    # managing date and time 
    df["DATETIME"] = pd.to_datetime(df["DATETIME"])
    df["DATETIME"] = df["DATETIME"].astype('int64')

    # Turning attraction name (str) into a label 0,1,2
    df["ENTITY_DESCRIPTION_SHORT"] = df["ENTITY_DESCRIPTION_SHORT"].astype("category").cat.codes 

    # Filling in missing NaN time to parade 1 and time to night show by the average times in the column 
    mean_time_to_parade1 = df["TIME_TO_PARADE_1"].mean(numeric_only=True)
    mean_time_to_night_show = df["TIME_TO_NIGHT_SHOW"].mean(numeric_only=True)
    df = df.fillna({"TIME_TO_PARADE_1": mean_time_to_parade1, "TIME_TO_NIGHT_SHOW": mean_time_to_night_show})

    if not validation:
        y = df["WAIT_TIME_IN_2H"]
        df = df.drop(columns=["WAIT_TIME_IN_2H"])
        # Data normalization 
        df = StandardScaler().fit_transform(df)
        X = torch.tensor(df, dtype=torch.float32).to(device)
        y = torch.tensor(y.values, dtype=torch.float32).view(-1, 1).to(device)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        return X_train, X_test, y_train, y_test
    else:
        df = StandardScaler().fit_transform(df)
        X = torch.tensor(df, dtype=torch.float32).to(device)
        return X

path = Path("/Users/antoinechosson/Desktop/hackathon_eleven/hackathon_data/waiting_times_train.csv")
X_train, X_test, y_train, y_test = data_processing(path, False)

# --- MODEL ---------------

# Hyperparameters 
epochs = 40000
lr = 0.001

class ThemeParkModel(nn.Module):
    def __init__(self, n_features, n_outputs):
        super().__init__()
        self.linear = nn.Linear(n_features, n_outputs)

    def forward(self, x):
        y_pred = self.linear(x)
        return y_pred
    
n_features = X_train.shape[1]
theme_park_model_V0 = ThemeParkModel(n_features, n_outputs = 1)

# Define loss (MSE) and Optimizer (Adam)
rmse = nn.MSELoss()
optimizer = torch.optim.Adam(theme_park_model_V0.parameters(), lr)

for epoch in range (epochs): 

    # train 
    theme_park_model_V0.train()
    y_pred = theme_park_model_V0(X_train)
    loss = rmse(y_pred,y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # test 
    theme_park_model_V0.eval()
    with torch.inference_mode(): 
        test_pred = theme_park_model_V0(X_test)
        test_loss = rmse(test_pred,y_test.type(torch.float))

        if epoch % 100 == 0 : 
            print(epoch, test_loss)


# VALIDATION

# Run model on validation 

save_path = "/Users/antoinechosson/Desktop/hackathon_eleven/theme_park_model.pt"
torch.save(theme_park_model_V0.state_dict(), save_path)
model_V0 = ThemeParkModel(n_features, n_outputs = 1)
model_V0.load_state_dict(torch.load(save_path, weights_only=True))

model_V0.eval()

validation_path = "/Users/antoinechosson/Desktop/hackathon_eleven/hackathon_data/waiting_times_X_test_val.csv"
X_validation = data_processing(validation_path, True)
with torch.inference_mode(): 
    validation_pred = theme_park_model_V0(X_validation)

# Format into submission form 

answer_df = pd.read_csv(validation_path)
answer_df["y_pred"] = validation_pred.cpu().numpy().flatten()
answer_df["KEY"] = "Validation"
answer_df.drop(columns = ["ADJUST_CAPACITY","DOWNTIME","CURRENT_WAIT_TIME","TIME_TO_PARADE_1","TIME_TO_PARADE_2","TIME_TO_NIGHT_SHOW"], inplace=True)

answer_df.to_csv("/Users/antoinechosson/Desktop/hackathon_eleven/submit.csv", index=False)







