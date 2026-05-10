from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml import Pipeline

def load_and_preprocess_data(spark, data_path):
    # Load CSV with schema inference
    df = spark.read.option("inferSchema", "true").option("header", "true").csv(data_path)
    
    # Drop rows with nulls in features or label
    feature_cols = [c for c in df.columns if c != 'median_house_value']
    df_clean = df.na.drop(subset=feature_cols + ['median_house_value'])
    
    # Assemble feature vector
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    pipeline = Pipeline(stages=[assembler])
    data_featured = pipeline.fit(df_clean).transform(df_clean) \
                       .select("features", "median_house_value")
    
    # Split data
    train_data, test_data = data_featured.randomSplit([0.8, 0.2], seed=42)
    return train_data, test_data