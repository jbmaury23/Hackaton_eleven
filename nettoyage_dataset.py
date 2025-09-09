import pandas as pd
import numpy as np

# Chargement des fichiers (adapter les chemins)
waiting_times = pd.read_csv('waiting_times_train.csv', parse_dates=['DATETIME'])
weather = pd.read_csv('weather_data.csv', parse_dates=['DATETIME'])

# Aperçu rapide
print(waiting_times.head())
print(weather.head())


# Nettoyage des colonnes d'événements

def clean_event_time(x):
    try:
        x = float(x)
        # Remplacer valeurs négatives ou aberrantes par NaN
        return x if x >= 0 else np.nan
    except:
        return np.nan

for col in ['TIME_TO_PARADE_1', 'TIME_TO_PARADE_2', 'TIME_TO_NIGHT_SHOW']:
    if col in waiting_times.columns:
        waiting_times[col] = waiting_times[col].apply(clean_event_time)

# Remplacer éventuelles NaN par une valeur neutre ou moyenne (exemple : max d'attente possible)
for col in ['TIME_TO_PARADE_1', 'TIME_TO_PARADE_2', 'TIME_TO_NIGHT_SHOW']:
    if col in waiting_times.columns:
        waiting_times[col].fillna(waiting_times[col].max(), inplace=True)

# Vérifier valeurs négatives dans CURRENT_WAIT_TIME ou WAIT_TIME_IN_2H (à traiter si existant)
waiting_times['CURRENT_WAIT_TIME'] = waiting_times['CURRENT_WAIT_TIME'].apply(lambda x: x if x >= 0 else np.nan)
waiting_times['WAIT_TIME_IN_2H'] = waiting_times['WAIT_TIME_IN_2H'].apply(lambda x: x if x >= 0 else np.nan)

# Remplacer NaN dans ces colonnes par interpolation ou moyenne locale si nécessaire
waiting_times['CURRENT_WAIT_TIME'].fillna(method='ffill', inplace=True)
waiting_times['WAIT_TIME_IN_2H'].fillna(method='ffill', inplace=True)

# Fusion des datasets sur DATETIME (inner join pour garder uniquement les timestamps communs)
data_merged = pd.merge(waiting_times, weather, on='DATETIME', how='inner')

# Aperçu final
print(data_merged.info())
print(data_merged.head())

# Sauvegarder le dataset nettoyé pour la suite
data_merged.to_csv('waiting_times_train_cleaned.csv', index=False)
