import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Charger un CSV (exemple)
df = pd.read_csv("C:/Users/jbmau/Documents/Jean-Baptiste/000Ponts/2A/0__IMI/Hackaton/weather_data.csv")

# Calculer la matrice de corrélation
correlation_matrix = df.corr()

print(correlation_matrix)

# Visualiser avec une heatmap
plt.figure(figsize=(8,6))
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Matrice de corrélation")
plt.show()