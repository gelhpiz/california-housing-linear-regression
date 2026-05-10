from pyspark.sql import SparkSession
from src.preprocess import load_and_preprocess_data
from src.train import train_model, evaluate_model
from src.visualize import plot_predictions

def main():
    # Initialize Spark
    spark = SparkSession.builder.appName("LinearRegressionLab").getOrCreate()
    print(f"Spark version: {spark.version}")

    # Path to your CSV file (adjust if needed)
    data_path = "data/california_housing_train.csv"
    
    # Load and preprocess
    train_data, test_data = load_and_preprocess_data(spark, data_path)
    print(f"Training records: {train_data.count()}")
    print(f"Test records: {test_data.count()}")
    
    # Train model
    model = train_model(train_data)
    print(f"Coefficients: {model.coefficients}")
    print(f"Intercept: {model.intercept}")
    
    # Evaluate
    predictions, rmse, r2 = evaluate_model(model, test_data)
    print(f"RMSE on test set = {rmse}")
    print(f"R² on test set = {r2}")
    
    # Visualize
    plot_predictions(predictions)
    
    spark.stop()

if __name__ == "__main__":
    main()