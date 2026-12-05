# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Notebook analysis with PySpark
# MAGIC Load the cleaned order table and explore it.

# COMMAND ----------

import matplotlib.pyplot as plt
from pyspark.sql import functions as F

df = spark.table("workspace.amazon_sales_project.silver_orders")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Size, schema and sample

# COMMAND ----------

print(f"Rows: {df.count():,}   Columns: {len(df.columns)}")
df.printSchema()
display(df.limit(10))

# COMMAND ----------

display(df.agg(F.min("order_date").alias("first_date"), F.max("order_date").alias("last_date"),
               F.countDistinct("category").alias("categories"), F.countDistinct("region").alias("regions"),
               F.countDistinct("payment_method").alias("payment_methods"), F.countDistinct("product_id").alias("product_ids")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Summary statistics and missing values

# COMMAND ----------

numeric = ["price", "discount_percent", "quantity", "revenue", "profit", "rating", "review_count"]
display(df.select(numeric).summary())

# COMMAND ----------

display(df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Comparing groups

# COMMAND ----------

display(
    df.groupBy("region")
    .agg(F.count("*").alias("orders"), F.round(F.sum("revenue"), 0).alias("revenue"),
         F.round(F.avg("revenue"), 2).alias("avg_order_value"), F.round(F.avg("rating"), 2).alias("avg_rating"))
    .orderBy(F.col("revenue").desc())
)

# COMMAND ----------

display(df.groupBy("price_band").agg(F.count("*").alias("orders"), F.round(F.sum("revenue"), 0).alias("revenue")).orderBy("price_band"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Does one product id mean one product?

# COMMAND ----------

display(
    df.groupBy("product_id")
    .agg(F.count("*").alias("orders"), F.countDistinct("category").alias("categories"), F.countDistinct("price").alias("prices"))
    .orderBy(F.col("categories").desc(), F.col("prices").desc(), "product_id")
    .limit(10)
)

# COMMAND ----------

# MAGIC %md
# MAGIC No: the same id appears with different categories and prices, so this project does not analyse single products.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Correlations with order revenue

# COMMAND ----------

others = ["price", "quantity", "discount_percent", "rating", "review_count"]
correlations = [(c, round(df.stat.corr("revenue", c), 3)) for c in others]
display(spark.createDataFrame(correlations, "variable STRING, correlation_with_revenue DOUBLE"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Charts

# COMMAND ----------

monthly = df.groupBy("month_start").agg(F.sum("revenue").alias("revenue")).orderBy("month_start").toPandas()
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(monthly["month_start"], monthly["revenue"], marker="o")
ax.set_ylim(bottom=0)
ax.set_title("Revenue by month")
ax.set_ylabel("Revenue")
plt.show()

# COMMAND ----------

discounts = df.groupBy("discount_percent").agg(F.avg("quantity").alias("units")).orderBy("discount_percent").toPandas()
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(discounts["discount_percent"].astype(str), discounts["units"])
ax.set_title("Average units per order by discount")
ax.set_xlabel("Discount (%)")
ax.set_ylabel("Units per order")
plt.show()

# COMMAND ----------

values = df.select("revenue").toPandas()
fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(values["revenue"], bins=40)
ax.set_title("Distribution of order revenue")
ax.set_xlabel("Revenue per order")
ax.set_ylabel("Number of orders")
plt.show()
