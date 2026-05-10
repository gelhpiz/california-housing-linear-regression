from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator

def train_model(train_data):
    lr = LinearRegression(featuresCol="features", labelCol="median_house_value")
    model = lr.fit(train_data)
    return model

def evaluate_model(model, test_data):
    predictions = model.transform(test_data)
    evaluator_rmse = RegressionEvaluator(labelCol="median_house_value", 
                                         predictionCol="prediction", 
                                         metricName="rmse")
    evaluator_r2 = RegressionEvaluator(labelCol="median_house_value", 
                                       predictionCol="prediction", 
                                       metricName="r2")
    rmse = evaluator_rmse.evaluate(predictions)
    r2 = evaluator_r2.evaluate(predictions)
    return predictions, rmse, r2