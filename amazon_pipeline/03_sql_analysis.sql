-- Databricks notebook source
-- MAGIC %md
-- MAGIC # 03 - SQL analysis
-- MAGIC Analytical queries on the cleaned Delta tables.

-- COMMAND ----------

USE workspace.amazon_sales_project;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Query 1: Which categories earn the most? (aggregation and window share)

-- COMMAND ----------

SELECT category,
       COUNT(*) AS orders,
       SUM(quantity) AS units,
       ROUND(SUM(revenue), 0) AS revenue,
       ROUND(AVG(revenue), 2) AS avg_order_value,
       ROUND(100 * SUM(revenue) / SUM(SUM(revenue)) OVER (), 2) AS revenue_share_pct,
       ROUND(AVG(rating), 2) AS avg_rating
FROM silver_orders
GROUP BY category
ORDER BY revenue DESC;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Query 2: How does revenue change month by month? (CTE and LAG)

-- COMMAND ----------

WITH monthly AS (
  SELECT month_start, COUNT(*) AS orders, SUM(revenue) AS revenue
  FROM silver_orders
  GROUP BY month_start
)
SELECT month_start,
       orders,
       ROUND(revenue, 0) AS revenue,
       ROUND(100 * (revenue - LAG(revenue) OVER (ORDER BY month_start))
             / LAG(revenue) OVER (ORDER BY month_start), 1) AS change_from_previous_month_pct
FROM monthly
ORDER BY month_start;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Query 3: Which categories grew from 2022 to 2023? (conditional aggregation)

-- COMMAND ----------

SELECT category,
       ROUND(SUM(CASE WHEN order_year = 2022 THEN revenue ELSE 0 END), 0) AS revenue_2022,
       ROUND(SUM(CASE WHEN order_year = 2023 THEN revenue ELSE 0 END), 0) AS revenue_2023,
       ROUND(100 * (SUM(CASE WHEN order_year = 2023 THEN revenue ELSE 0 END)
                    - SUM(CASE WHEN order_year = 2022 THEN revenue ELSE 0 END))
             / SUM(CASE WHEN order_year = 2022 THEN revenue ELSE 0 END), 2) AS growth_pct
FROM silver_orders
GROUP BY category
ORDER BY growth_pct DESC;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Query 4: Top 3 categories in every region (CTE, RANK and QUALIFY)

-- COMMAND ----------

WITH region_sales AS (
  SELECT region, category, COUNT(*) AS orders, ROUND(SUM(revenue), 0) AS revenue
  FROM silver_orders
  GROUP BY region, category
)
SELECT region, category, orders, revenue
FROM region_sales
QUALIFY RANK() OVER (PARTITION BY region ORDER BY revenue DESC) <= 3
ORDER BY region, revenue DESC;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Query 5: Do bigger discounts sell more units?

-- COMMAND ----------

SELECT discount_percent,
       COUNT(*) AS orders,
       ROUND(AVG(quantity), 3) AS avg_units_per_order,
       ROUND(AVG(revenue), 2) AS avg_order_value,
       ROUND(SUM(discount_amount), 0) AS total_discount_given
FROM silver_orders
GROUP BY discount_percent
ORDER BY discount_percent;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Query 6: Which payment methods does each region use? (window over groups)

-- COMMAND ----------

SELECT region,
       payment_method,
       COUNT(*) AS orders,
       ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY region), 2) AS share_of_region_pct
FROM silver_orders
GROUP BY region, payment_method
ORDER BY region, orders DESC;
