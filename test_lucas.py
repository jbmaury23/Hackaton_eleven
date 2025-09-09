import numpy as np
a = np.linspace(1, 10, 50)
print(a)

b = np.linspace(1, 5, 20)
print(b)

import pandas as pd

# Création d'un petit tableau (DataFrame)
data = {
    "Nom": ["Lucas", "Alice", "Bob"],
    "Âge": [22, 25, 30]
}

df = pd.DataFrame(data)

# Affiche le tableau
print(df)
