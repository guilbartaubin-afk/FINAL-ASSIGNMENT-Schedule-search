import pandas as pd
import numpy as np

# Lecture du fichier CSV créé par le programme C
df = pd.read_csv('mesures_wcet.csv')
temps = df['Execution_Time_ms']

print("--- Statistiques de la Tache 1 ---")
print(f"Min        : {np.min(temps):.4f} ms")
print(f"Q1 (25%)   : {np.percentile(temps, 25):.4f} ms")
print(f"Q2 (Mediane): {np.percentile(temps, 50):.4f} ms")
print(f"Q3 (75%)   : {np.percentile(temps, 75):.4f} ms")
print(f"Max (WCET) : {np.max(temps):.4f} ms")


C1 = np.max(temps)  # WCET de la tâche
T1 = 100.0        # Période de la tâche (en ms)