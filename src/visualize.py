import matplotlib.pyplot as plt
import seaborn as sns

def plot_predictions(predictions_df):
    pandas_df = predictions_df.select("median_house_value", "prediction").toPandas()
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='median_house_value', y='prediction', data=pandas_df)
    plt.xlabel("Valores Reales")
    plt.ylabel("Predicciones")
    plt.title("Predicciones del Modelo de Regresión Lineal vs Valores Reales")
    plt.plot([pandas_df['median_house_value'].min(), pandas_df['median_house_value'].max()],
             [pandas_df['median_house_value'].min(), pandas_df['median_house_value'].max()],
             color='red', linestyle='--')
    plt.grid(True)
    plt.show()