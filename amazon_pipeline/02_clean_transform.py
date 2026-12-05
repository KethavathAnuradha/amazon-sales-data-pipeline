# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Cleaning and transformation (Silver and Gold layers)
# MAGIC The Kaggle file is published as "cleaned data". This notebook does not trust that name:
# MAGIC it converts the types, tests every rule, separates bad rows and records how many rows each check found.

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window

S = "workspace.amazon_sales_project"
bronze = spark.table(f"{S}.bronze_sales")
bronze_rows = bronze.count()
print(f"Bronze rows: {bronze_rows:,}")


def save(df, name):
    df.write.format("delta").mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{S}.{name}")
    print(f"{name}: {spark.table(f'{S}.{name}').count():,} rows")


# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Fix data types and text
# MAGIC `try_cast` turns a value that cannot be converted into NULL, so the next step can find it.

# COMMAND ----------

typed = bronze.select(
    F.expr("try_cast(trim(order_id) AS BIGINT)").alias("order_id"),
    F.expr("try_cast(trim(order_date) AS DATE)").alias("order_date"),
    F.expr("try_cast(trim(product_id) AS BIGINT)").alias("product_id"),
    F.trim("product_category").alias("category"),
    F.expr("try_cast(trim(price) AS DOUBLE)").alias("price"),
    F.expr("try_cast(trim(discount_percent) AS INT)").alias("discount_percent"),
    F.expr("try_cast(trim(quantity_sold) AS INT)").alias("quantity"),
    F.trim("customer_region").alias("region"),
    F.trim("payment_method").alias("payment_method"),
    F.expr("try_cast(trim(rating) AS DOUBLE)").alias("rating"),
    F.expr("try_cast(trim(review_count) AS INT)").alias("review_count"),
    F.expr("try_cast(trim(discounted_price) AS DOUBLE)").alias("discounted_price"),
    F.expr("try_cast(trim(total_revenue) AS DOUBLE)").alias("revenue"),
    F.expr("try_cast(trim(profit) AS DOUBLE)").alias("profit"),
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Quality rules
# MAGIC A row that breaks any rule goes to `rejected_rows` and is not used in the analysis.

# COMMAND ----------

required = ["order_id", "order_date", "product_id", "category", "price", "discount_percent", "quantity",
            "region", "payment_method", "rating", "review_count", "discounted_price", "revenue", "profit"]

missing_value = F.lit(False)
for column in required:
    missing_value = missing_value | F.col(column).isNull()
for column in ["category", "region", "payment_method"]:
    missing_value = missing_value | (F.col(column) == "")

rules = {
    "Missing or unreadable value": missing_value,
    "Price, quantity or revenue not positive": (F.col("price") <= 0) | (F.col("quantity") <= 0) | (F.col("revenue") <= 0),
    "Discount outside 0-100 percent": (F.col("discount_percent") < 0) | (F.col("discount_percent") > 100),
    "Rating outside 1-5": (F.col("rating") < 1) | (F.col("rating") > 5),
    "Negative review count": F.col("review_count") < 0,
    "Discounted price does not match price and discount":
        F.abs(F.col("price") * (1 - F.col("discount_percent") / 100) - F.col("discounted_price")) > 0.011,
    "Revenue does not match discounted price x quantity":
        F.abs(F.col("discounted_price") * F.col("quantity") - F.col("revenue")) > 0.011,
}

# Exact copies of a row are removed first, then repeated order ids keep one row
no_copies = typed.dropDuplicates()
exact_copies = bronze_rows - no_copies.count()
one_per_order = Window.partitionBy("order_id").orderBy(F.col("order_date"), F.col("product_id"), F.col("revenue"))
numbered = no_copies.withColumn("row_number", F.row_number().over(one_per_order))
repeated_ids = numbered.where("row_number > 1 AND order_id IS NOT NULL").count()
unique = numbered.where("row_number = 1 OR order_id IS NULL").drop("row_number")

flags = [F.when(F.coalesce(rule, F.lit(False)), F.lit(name)) for name, rule in rules.items()]
checked = unique.withColumn("failed_rules", F.concat_ws("; ", *flags))
valid = checked.where("failed_rules = ''").drop("failed_rules")
save(checked.where("failed_rules <> ''"), "rejected_rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. New columns and the Silver table

# COMMAND ----------

silver = (
    valid
    .withColumn("category", F.initcap("category"))
    .withColumn("order_year", F.year("order_date"))
    .withColumn("order_month", F.month("order_date"))
    .withColumn("month_start", F.trunc("order_date", "month"))
    .withColumn("quarter", F.concat(F.lit("Q"), F.quarter("order_date")))
    .withColumn("day_name", F.date_format("order_date", "EEEE"))
    .withColumn("gross_amount", F.round(F.col("price") * F.col("quantity"), 2))
    .withColumn("discount_amount", F.round(F.col("price") * F.col("quantity") - F.col("revenue"), 2))
    .withColumn("price_band", F.when(F.col("price") < 100, "1. Under 100")
                .when(F.col("price") < 250, "2. 100 to 249")
                .when(F.col("price") < 400, "3. 250 to 399")
                .otherwise("4. 400 and above"))
    .withColumn("rating_band", F.when(F.col("rating") < 2.5, "1. Low (below 2.5)")
                .when(F.col("rating") < 3.5, "2. Medium (2.5 to 3.4)")
                .otherwise("3. High (3.5 and above)"))
)
save(silver, "silver_orders")
silver = spark.table(f"{S}.silver_orders")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Gold tables (ready for reporting)

# COMMAND ----------


def totals(df):
    return df.agg(
        F.count("*").alias("orders"),
        F.sum("quantity").alias("units"),
        F.round(F.sum("revenue"), 2).alias("revenue"),
        F.round(F.sum("discount_amount"), 2).alias("discount_amount"),
        F.round(F.sum("profit"), 2).alias("profit"),
    )


save(totals(silver.groupBy("order_date")), "gold_daily_sales")
save(totals(silver.groupBy("month_start", "category")), "gold_category_monthly")
save(totals(silver.groupBy("category", "region")), "gold_category_region")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Data quality log and final checks

# COMMAND ----------

silver_rows = silver.count()
rejected = spark.table(f"{S}.rejected_rows")

log = [("Exact duplicate rows", exact_copies, "removed"), ("Repeated order id", repeated_ids, "removed")]
for name in rules:
    log.append((name, rejected.where(F.instr("failed_rules", name) > 0).count(), "moved to rejected_rows"))

# product_id should describe one product. This is reported, not removed.
mixed = silver.groupBy("product_id").agg(F.countDistinct("category").alias("categories"),
                                         F.countDistinct("price").alias("prices"))
mixed_categories = mixed.where("categories > 1").count()
log.append(("Product ids used in more than one category", mixed_categories, "flagged only"))
log.append(("Product ids with more than one price", mixed.where("prices > 1").count(), "flagged only"))
not_five = silver.where(F.abs(F.col("profit") - 0.05 * F.col("revenue")) > 0.011).count()
log.append(("Orders where profit is not 5 percent of revenue", not_five, "flagged only"))

save(spark.createDataFrame(log, "check_name STRING, rows_found LONG, action STRING"), "data_quality_log")
display(spark.table(f"{S}.data_quality_log"))

# COMMAND ----------

assert silver_rows + rejected.count() + exact_copies + repeated_ids == bronze_rows, "Rows were lost"
assert silver_rows > 0, "silver_orders is empty"
assert silver.select("order_id").distinct().count() == silver_rows, "order_id is not unique"
silver_revenue = silver.agg(F.sum("revenue")).first()[0]
for table in ["gold_daily_sales", "gold_category_monthly", "gold_category_region"]:
    gold = spark.table(f"{S}.{table}").agg(F.sum("revenue").alias("r"), F.sum("orders").alias("o")).first()
    assert abs(gold["r"] - silver_revenue) < 10 and gold["o"] == silver_rows, f"{table} totals do not match Silver"
print(f"All checks passed. Silver rows: {silver_rows:,}  rejected: {rejected.count():,}  revenue: {silver_revenue:,.2f}")
display(silver.limit(10))
