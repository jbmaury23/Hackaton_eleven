# analysis_eda.ipynb

# Import des librairies
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Chargement des données nettoyées
data = pd.read_csv('waiting_times_train_cleaned.csv', parse_dates=['DATETIME'])

# 1. Création des features temporelles
data['hour'] = data['DATETIME'].dt.hour
data['dayofweek'] = data['DATETIME'].dt.dayofweek
data['date'] = data['DATETIME'].dt.date

# 2. Vue d’ensemble des données
print("Aperçu des données :")
print(data.head())
print("\nInfo des colonnes :")
print(data.info())
print("\nStatistiques descriptives :")
print(data.describe())

# 3. Visualisation - Temps d’attente moyen par heure & attraction
plt.figure(figsize=(12,6))
sns.lineplot(data=data, x='hour', y='WAIT_TIME_IN_2H', hue='ENTITY_DESCRIPTION_SHORT', ci=None)
plt.title('Temps d\'attente moyen par heure et attraction')
plt.ylabel('Temps d\'attente moyen (minutes)')
plt.xlabel('Heure de la journée')
plt.grid(True)
plt.show()

# 4. Distribution des temps d’attente par attraction
plt.figure(figsize=(12,6))
sns.histplot(data=data, x='WAIT_TIME_IN_2H', bins=30, hue='ENTITY_DESCRIPTION_SHORT', element='step', stat='density', common_norm=False)
plt.title('Distribution des temps d\'attente dans 2h par attraction')
plt.xlabel('Temps d\'attente (minutes)')
plt.show()

# 5. Heatmap de la corrélation entre variables numériques
plt.figure(figsize=(12,10))
corr = data.select_dtypes(include=['float64', 'int64', 'int32']).corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Matrice de corrélation des variables numériques')
plt.show()

# 6. Temps d’attente moyen par jour de la semaine et attraction
plt.figure(figsize=(12,6))
sns.barplot(data=data, x='dayofweek', y='WAIT_TIME_IN_2H', hue='ENTITY_DESCRIPTION_SHORT')
plt.title('Temps d\'attente moyen par jour de la semaine et attraction')
plt.xlabel('Jour de la semaine (0 = Lundi)')
plt.ylabel('Temps d\'attente moyen (minutes)')
plt.show()

# 7. Impact de la météo (exemple : température) sur le temps d’attente
plt.figure(figsize=(12,6))
sns.scatterplot(data=data, x='temp', y='WAIT_TIME_IN_2H', hue='ENTITY_DESCRIPTION_SHORT', alpha=0.5)
plt.title('Relation entre température et temps d\'attente')
plt.xlabel('Température (°C)')
plt.ylabel('Temps d\'attente dans 2h (minutes)')
plt.show()

# 8. Scatter plot temps d’attente vs capacité
plt.figure(figsize=(10,6))
sns.scatterplot(data=data, x='ADJUST_CAPACITY', y='WAIT_TIME_IN_2H', hue='ENTITY_DESCRIPTION_SHORT')
plt.title("Relation entre capacité ajustée et temps d'attente")
plt.xlabel("Capacité ajustée")
plt.ylabel("Temps d'attente dans 2h (minutes)")
plt.show()

