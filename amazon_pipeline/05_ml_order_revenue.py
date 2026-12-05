# Databricks notebook source
# MAGIC %md
# MAGIC # 05 - Machine learning (bonus): estimate the revenue of an order
# MAGIC PySpark MLlib **regression**.
# MAGIC
# MAGIC * Inputs: price, discount, quantity, category, region and payment method.
# MAGIC * Split by time: the newest 20% of the period is the test set.
# MAGIC * Linear Regression and Random Forest are compared with a baseline that always predicts the average.
# MAGIC * **R2** of 0 means no better than the average; 1 means perfect.
# MAGIC
# MAGIC **Important:** in this data revenue = price x (1 - discount) x quantity. A high score is therefore expected.
# MAGIC It shows that a model can learn the relationship; it is not a business discovery.

# COMMAND ----------

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.sql import functions as F

S = "workspace.amazon_sales_project"

# COMMAND ----------

data = (
    spark.table(f"{S}.silver_orders")
    .withColumn("label", F.col("revenue"))
    .withColumn("day_number", F.unix_date("order_date"))
)
numeric = ["price", "discount_percent", "quantity"]
categorical = ["category", "region", "payment_method"]
data = data.dropna(subset=numeric + categorical + ["label"])

low, high = data.agg(F.min("day_number"), F.max("day_number")).first()
split_day = low + int((high - low) * 0.8)
train = data.where(F.col("day_number") <= split_day)
test = data.where(F.col("day_number") > split_day)
train_rows, test_rows = train.count(), test.count()
print(f"train rows {train_rows:,}   test rows {test_rows:,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Train and evaluate

# COMMAND ----------

stages = [StringIndexer(inputCol=c, outputCol=f"{c}_index", handleInvalid="keep") for c in categorical]
stages.append(OneHotEncoder(inputCols=[f"{c}_index" for c in categorical], outputCols=[f"{c}_vec" for c in categorical]))
stages.append(VectorAssembler(inputCols=numeric + [f"{c}_vec" for c in categorical], outputCol="features"))

estimators = {
    "Linear Regression": LinearRegression(featuresCol="features", labelCol="label"),
    "Random Forest": RandomForestRegressor(featuresCol="features", labelCol="label", numTrees=30, maxDepth=8,
                                           featureSubsetStrategy="all", seed=42),
}


def score(predictions, metric):
    return RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName=metric).evaluate(predictions)


average = train.agg(F.avg("label")).first()[0]
baseline = test.withColumn("prediction", F.lit(float(average)))
results = [("Baseline (always the average)", score(baseline, "rmse"), score(baseline, "mae"), score(baseline, "r2"))]
scored = {}
for name, estimator in estimators.items():
    model = Pipeline(stages=stages + [estimator]).fit(train)
    predictions = model.transform(test)
    results.append((name, score(predictions, "rmse"), score(predictions, "mae"), score(predictions, "r2")))
    scored[name] = predictions

metrics = (
    spark.createDataFrame(results, "model STRING, rmse DOUBLE, mae DOUBLE, r2 DOUBLE")
    .select("model", F.round("rmse", 2).alias("rmse"), F.round("mae", 2).alias("mae"), F.round("r2", 4).alias("r2"))
    .withColumn("train_rows", F.lit(train_rows))
    .withColumn("test_rows", F.lit(test_rows))
    .withColumn("trained_at", F.current_timestamp())
)
metrics.write.format("delta").mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{S}.ml_model_metrics")
display(spark.table(f"{S}.ml_model_metrics").orderBy("rmse"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save test predictions from the model with the lowest error

# COMMAND ----------

best_name, best_rmse, _, best_r2 = min(results[1:], key=lambda r: r[1])
output = scored[best_name].select(
    "order_id", "order_date", "month_start", "category", "region",
    F.col("revenue").alias("actual_revenue"),
    F.round("prediction", 2).alias("predicted_revenue"),
    F.lit(best_name).alias("model"),
)
output.write.format("delta").mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{S}.ml_revenue_predictions")
display(spark.table(f"{S}.ml_revenue_predictions").orderBy("order_id").limit(10))

print(f"Best model: {best_name}, RMSE {best_rmse:.2f}, R2 {best_r2:.4f}")
print("The score is high because revenue is calculated from price, discount and quantity.")
