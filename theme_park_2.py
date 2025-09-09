import pandas as pd

# Charger le fichier CSV
train_path = 'C:/Users/jbmau/Documents/Jean-Baptiste/000Ponts/2A/0__IMI/Hackaton/weather_data.csv'
train_set = pd.read_csv(train_path)
# Choisir la colonne (par exemple "Nom")
colonne = "snow_1h"

# Nombre total de lignes
total = len(train_set[colonne])

# Nombre de valeurs non vides (ni NaN ni cellule vide)
non_vides = train_set[colonne].notna().sum()

# Pourcentage de cases remplies
pourcentage = (non_vides / total) * 100

print(f"Pourcentage de cases remplies dans la colonne '{colonne}' : {pourcentage:.2f}%")