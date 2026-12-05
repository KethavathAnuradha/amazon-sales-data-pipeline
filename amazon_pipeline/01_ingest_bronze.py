# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - CSV ingestion (Bronze layer)
# MAGIC **Source:** Amazon sales CSV file downloaded from Kaggle (data source Option B).
# MAGIC
# MAGIC Before running: upload the downloaded ZIP file (or the CSV file) to the Volume
# MAGIC `/Volumes/workspace/amazon_sales_project/raw`. The first cell creates the Volume.
# MAGIC
# MAGIC This notebook unzips the file, reads the CSV with PySpark and saves it as a Bronze Delta table.

# COMMAND ----------

CATALOG = "workspace"
SCHEMA = "amazon_sales_project"
VOLUME = "raw"
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")
VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
print(VOLUME_PATH)

# COMMAND ----------

import glob
import os
import shutil
import zipfile

from pyspark.sql import functions as F

CSV_NAME = "cleaned_dataset.csv"
EXTRACT_PATH = f"{VOLUME_PATH}/extracted"
os.makedirs(EXTRACT_PATH, exist_ok=True)

# Unzip any uploaded ZIP file. Only CSV files are taken, and folder names inside the ZIP are ignored.
for archive in sorted(glob.glob(f"{VOLUME_PATH}/*.zip"), key=os.path.getmtime):
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            name = os.path.basename(member)
            if name.lower().endswith(".csv"):
                with z.open(member) as source, open(f"{EXTRACT_PATH}/{name}", "wb") as target:
                    shutil.copyfileobj(source, target)
                print("Extracted", name)

# A CSV file uploaded directly (not zipped) is also accepted
for path in glob.glob(f"{VOLUME_PATH}/*.csv"):
    shutil.copyfile(path, f"{EXTRACT_PATH}/{os.path.basename(path)}")

assert os.path.exists(f"{EXTRACT_PATH}/{CSV_NAME}"), f"Upload the dataset ZIP to {VOLUME_PATH}. Missing: {CSV_NAME}"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load the CSV into a Bronze Delta table
# MAGIC Bronze keeps the raw text values. Types are fixed in notebook 02.

# COMMAND ----------

raw = (
    spark.read.option("header", True)
    .csv(f"{EXTRACT_PATH}/{CSV_NAME}")
    .withColumn("source_file", F.lit(CSV_NAME))
    .withColumn("ingested_at", F.current_timestamp())
)
target = f"{CATALOG}.{SCHEMA}.bronze_sales"
# Full load: running again replaces the table, so rows are never duplicated
raw.write.format("delta").mode("overwrite").option("overwriteSchema", True).saveAsTable(target)

rows = spark.table(target).count()
assert rows > 0, f"{target} is empty"
print(f"{target}: {rows:,} rows")

# COMMAND ----------

spark.table(f"{CATALOG}.{SCHEMA}.bronze_sales").printSchema()
display(spark.table(f"{CATALOG}.{SCHEMA}.bronze_sales").limit(10))
