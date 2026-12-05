# Databricks notebook source
# MAGIC %md
# MAGIC # 06 - Deploy the dashboard and the automated pipeline (bonus)
# MAGIC Run this once. It creates (or updates):
# MAGIC 1. A **Databricks Job (Workflow)** that runs notebooks 01-05 in order and starts it once now (a daily schedule is created **paused**)
# MAGIC 2. A **Databricks AI/BI (SQL) dashboard** with filters, counters and charts

# COMMAND ----------

import json
import time

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
me = w.current_user.me().user_name
FOLDER = f"/Users/{me}/amazon_pipeline"
JOB_NAME = "amazon_sales_pipeline"
DASHBOARD_NAME = "Amazon Sales Dashboard"
S = "workspace.amazon_sales_project"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Automated pipeline (Databricks Job)

# COMMAND ----------

def task(key, notebook, depends_on=None):
    t = {"task_key": key, "notebook_task": {"notebook_path": f"{FOLDER}/{notebook}", "source": "WORKSPACE"}}
    if depends_on:
        t["depends_on"] = [{"task_key": depends_on}]
    return t


job_settings = {
    "name": JOB_NAME,
    "tasks": [
        task("ingest_csv", "01_ingest_bronze"),
        task("clean_transform", "02_clean_transform", "ingest_csv"),
        task("sql_analysis", "03_sql_analysis", "clean_transform"),
        task("notebook_analysis", "04_exploration", "clean_transform"),
        task("ml_order_revenue", "05_ml_order_revenue", "clean_transform"),
    ],
    "schedule": {"quartz_cron_expression": "0 0 6 * * ?", "timezone_id": "Asia/Karachi", "pause_status": "PAUSED"},
    "max_concurrent_runs": 1,
    "queue": {"enabled": True},
}

existing = w.api_client.do("GET", "/api/2.2/jobs/list", query={"name": JOB_NAME}).get("jobs", [])
if existing:
    job_id = existing[0]["job_id"]
    w.api_client.do("POST", "/api/2.2/jobs/reset", body={"job_id": job_id, "new_settings": job_settings})
else:
    job_id = w.api_client.do("POST", "/api/2.2/jobs/create", body=job_settings)["job_id"]
print("Job ID:", job_id)

# COMMAND ----------

run_id = w.api_client.do("POST", "/api/2.2/jobs/run-now", body={"job_id": job_id})["run_id"]
print("Started run:", run_id)
while True:
    run = w.api_client.do("GET", "/api/2.2/jobs/runs/get", query={"run_id": run_id})
    state = run["state"]["life_cycle_state"]
    print(state, {t["task_key"]: t["state"].get("result_state", t["state"]["life_cycle_state"]) for t in run["tasks"]})
    if state in ("TERMINATED", "SKIPPED", "INTERNAL_ERROR"):
        break
    time.sleep(30)
assert run["state"].get("result_state") == "SUCCESS", f"Pipeline run failed: {run['state']}"
print("Pipeline run succeeded")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Dashboard

# COMMAND ----------

def dataset(name, title, sql):
    return {"name": name, "displayName": title, "queryLines": [sql]}


def place(widget, x, y, width, height):
    return {"widget": widget, "position": {"x": x, "y": y, "width": width, "height": height}}


def text(name, markdown):
    return {"name": name, "multilineTextboxSpec": {"lines": [markdown]}}


def field(name, expression):
    return {"name": name, "expression": expression}


def visual(name, ds, fields, spec, title, disaggregated=False):
    spec["frame"] = {"showTitle": True, "title": title}
    query = {"datasetName": ds, "fields": fields, "disaggregated": disaggregated}
    return {"name": name, "queries": [{"name": "main_query", "query": query}], "spec": spec}


def counter(name, ds, fld, label, title):
    spec = {"version": 2, "widgetType": "counter",
            "encodings": {"value": {"fieldName": fld["name"], "displayName": label}}}
    return visual(name, ds, [fld], spec, title)


def chart(name, ds, kind, x, y, color, title, x_type, x_label, y_label, color_label=None, grouped=False):
    spec = {"version": 3, "widgetType": kind, "encodings": {
        "x": {"fieldName": x["name"], "scale": {"type": x_type}, "displayName": x_label},
        "y": {"fieldName": y["name"], "scale": {"type": "quantitative"}, "displayName": y_label},
    }}
    fields = [x, y]
    if color:
        spec["encodings"]["color"] = {"fieldName": color["name"], "scale": {"type": "categorical"}, "displayName": color_label}
        if color["name"] != x["name"]:
            fields.append(color)
    if grouped:
        spec["mark"] = {"layout": "group"}
    return visual(name, ds, fields, spec, title)


def table(name, ds, columns, title):
    fields = [field(c, f"`{c}`") for c, _ in columns]
    spec = {"version": 2, "widgetType": "table",
            "encodings": {"columns": [{"fieldName": c, "displayName": label} for c, label in columns]}}
    return visual(name, ds, fields, spec, title, disaggregated=True)


def filter_widget(name, column, datasets, title, kind="filter-multi-select"):
    queries, fields = [], []
    for ds in datasets:
        query_name = f"{name}_{ds}"
        queries.append({"name": query_name, "query": {
            "datasetName": ds, "fields": [field(column, f"`{column}`")], "disaggregated": False}})
        fields.append({"fieldName": column, "displayName": column, "queryName": query_name})
    spec = {"version": 2, "widgetType": kind, "encodings": {"fields": fields},
            "frame": {"showTitle": True, "title": title}}
    return {"name": name, "queries": queries, "spec": spec}


datasets = [
    dataset("orders", "Orders (silver)",
            f"SELECT order_id, order_date, category, region, payment_method, discount_percent, price_band, rating_band, "
            f"quantity, revenue, profit, discount_amount FROM {S}.silver_orders"),
    dataset("preds", "ML predictions",
            f"SELECT order_id, order_date, category, region, actual_revenue, predicted_revenue "
            f"FROM {S}.ml_revenue_predictions"),
    dataset("metrics", "ML model metrics",
            f"SELECT model, rmse, mae, r2, test_rows FROM {S}.ml_model_metrics ORDER BY rmse"),
]

category = field("category", "`category`")
region = field("region", "`region`")
month = field("monthly(order_date)", 'DATE_TRUNC("MONTH", `order_date`)')
revenue = field("sum(revenue)", "SUM(`revenue`)")
orders = field("count(order_id)", "COUNT(`order_id`)")
discount = field("discount_percent", "`discount_percent`")

sales_page = [
    place(text("title", "## Amazon sales overview"), 0, 0, 6, 1),
    place(filter_widget("f_category", "category", ["orders"], "Category"), 0, 1, 2, 2),
    place(filter_widget("f_region", "region", ["orders"], "Customer region"), 2, 1, 2, 2),
    place(filter_widget("f_date", "order_date", ["orders"], "Order date", "filter-date-range-picker"), 4, 1, 2, 2),
    place(counter("c_revenue", "orders", revenue, "Revenue", "Total revenue"), 0, 3, 2, 3),
    place(counter("c_orders", "orders", orders, "Orders", "Number of orders"), 2, 3, 2, 3),
    place(counter("c_value", "orders", field("avg(revenue)", "AVG(`revenue`)"), "Average", "Average order value"), 4, 3, 2, 3),
    place(chart("line_revenue", "orders", "line", month, revenue, None,
                "Monthly revenue", "temporal", "Month", "Revenue"), 0, 6, 6, 6),
    place(chart("bar_category", "orders", "bar", category, revenue, None,
                "Revenue by category", "categorical", "Category", "Revenue"), 0, 12, 3, 7),
    place(chart("bar_region", "orders", "bar", region, revenue, None,
                "Revenue by customer region", "categorical", "Region", "Revenue"), 3, 12, 3, 7),
    place(chart("bar_payment", "orders", "bar", field("payment_method", "`payment_method`"), orders, region,
                "Orders by payment method and region", "categorical", "Payment method", "Orders",
                color_label="Region"), 0, 19, 6, 6),
]

discount_page = [
    place(text("dc_title", "## Discounts, prices and ratings"), 0, 0, 6, 1),
    place(filter_widget("f_dc_category", "category", ["orders"], "Category"), 0, 1, 3, 2),
    place(filter_widget("f_dc_payment", "payment_method", ["orders"], "Payment method"), 3, 1, 3, 2),
    place(chart("bar_units", "orders", "bar", discount, field("avg(quantity)", "AVG(`quantity`)"), None,
                "Average units per order by discount (%)", "categorical", "Discount (%)", "Units per order"), 0, 3, 3, 6),
    place(chart("bar_value", "orders", "bar", discount, field("avg(revenue)", "AVG(`revenue`)"), None,
                "Average order value by discount (%)", "categorical", "Discount (%)", "Average order value"), 3, 3, 3, 6),
    place(chart("bar_price", "orders", "bar", field("price_band", "`price_band`"), revenue, None,
                "Revenue by price band", "categorical", "Price band", "Revenue"), 0, 9, 3, 6),
    place(chart("bar_rating", "orders", "bar", field("rating_band", "`rating_band`"), orders, None,
                "Orders by product rating", "categorical", "Rating band", "Orders"), 3, 9, 3, 6),
]

ml_page = [
    place(text("ml_title", "## Machine learning: estimated and actual revenue (newest orders)"), 0, 0, 6, 1),
    place(filter_widget("f_ml_category", "category", ["preds"], "Category"), 0, 1, 3, 2),
    place(filter_widget("f_ml_region", "region", ["preds"], "Customer region"), 3, 1, 3, 2),
    place(table("tbl_metrics", "metrics",
                [("model", "Model"), ("rmse", "RMSE"), ("mae", "MAE"), ("r2", "R2"), ("test_rows", "Test orders")],
                "Model comparison (revenue is calculated from the inputs, so high R2 is expected)"), 0, 3, 6, 4),
    place(chart("bar_actual", "preds", "bar", category, field("sum(actual_revenue)", "SUM(`actual_revenue`)"), None,
                "Actual revenue by category", "categorical", "Category", "Actual revenue"), 0, 7, 3, 6),
    place(chart("bar_pred", "preds", "bar", category, field("sum(predicted_revenue)", "SUM(`predicted_revenue`)"), None,
                "Predicted revenue by category", "categorical", "Category", "Predicted revenue"), 3, 7, 3, 6),
]

dashboard = {
    "datasets": datasets,
    "pages": [
        {"name": "sales", "displayName": "Sales overview", "layout": sales_page, "pageType": "PAGE_TYPE_CANVAS"},
        {"name": "discount_page", "displayName": "Discounts and ratings", "layout": discount_page, "pageType": "PAGE_TYPE_CANVAS"},
        {"name": "ml_page", "displayName": "ML revenue", "layout": ml_page, "pageType": "PAGE_TYPE_CANVAS"},
    ],
}

# COMMAND ----------

warehouse_id = list(w.warehouses.list())[0].id
body = {"display_name": DASHBOARD_NAME, "warehouse_id": warehouse_id, "serialized_dashboard": json.dumps(dashboard)}

found = None
for d in w.api_client.do("GET", "/api/2.0/lakeview/dashboards", query={"page_size": 100}).get("dashboards", []):
    if d.get("display_name") == DASHBOARD_NAME:
        found = d["dashboard_id"]
if found:
    result = w.api_client.do("PATCH", f"/api/2.0/lakeview/dashboards/{found}", body=body)
else:
    result = w.api_client.do("POST", "/api/2.0/lakeview/dashboards", body={**body, "parent_path": FOLDER})

url = f"{w.config.host}/dashboardsv3/{result['dashboard_id']}"
displayHTML(f'<a href="{url}" target="_blank">Open the {DASHBOARD_NAME}</a>')
print(url)
