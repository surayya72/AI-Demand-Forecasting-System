import gradio as gr
import pandas as pd
import calendar

from model import load_artifacts
from analytics import predict_dashboard

# Load dataset
df = pd.read_csv("walmart_dataset.csv")

# Fix columns
df["Date"] = pd.to_datetime(df["Date"])

dept_map = {
    1: "Electronics", 2: "Clothing", 3: "Grocery", 4: "Furniture",
    5: "Sports", 6: "Toys", 7: "Beauty", 8: "Pharmacy",
    9: "Automotive", 10: "Home Decor", 11: "Footwear",
    12: "Accessories", 13: "Stationery", 14: "Appliances",
    15: "Health Care", 16: "Baby Products", 17: "Pet Supplies",
    18: "Books", 19: "Music", 20: "Garden"
}

df["Dept_Name"] = df["Dept"].map(dept_map).fillna("Other")

# Load model
model, le, features = load_artifacts()

# Prediction function
def run_dashboard(dept, year, month, day):
    return predict_dashboard(
        model, le, features, df,
        dept,
        int(year),
        int(month),
        int(day)
    )

# Fix days dynamically
def update_days(year, month):
    max_day = calendar.monthrange(int(year), int(month))[1]
    return gr.Dropdown(choices=list(range(1, max_day + 1)), value=1)

years = list(range(df["Date"].dt.year.min(), 2036))
months = list(range(1, 13))

with gr.Blocks(title="AI Demand Forecasting") as demo:

    gr.Markdown("# 🛒 AI Demand Forecasting Dashboard")

    dept_input = gr.Dropdown(
        choices=sorted(df["Dept_Name"].unique()),
        label="Select Department"
    )

    with gr.Row():
        year_input = gr.Dropdown(choices=years, value=2025, label="Year")
        month_input = gr.Dropdown(choices=months, value=1, label="Month")
        day_input = gr.Dropdown(choices=list(range(1, 32)), value=1, label="Day")

    year_input.change(update_days, [year_input, month_input], day_input)
    month_input.change(update_days, [year_input, month_input], day_input)

    btn = gr.Button("🚀 Analyze Demand")

    sales = gr.Textbox(label="Predicted Sales")
    demand = gr.Textbox(label="Demand Level")
    rec = gr.Textbox(label="Recommendation")
    insight = gr.Textbox(label="Insights")

    trend = gr.Plot()
    bar = gr.Plot()

    btn.click(
        run_dashboard,
        inputs=[dept_input, year_input, month_input, day_input],
        outputs=[sales, demand, rec, insight, trend, bar]
    )

demo.launch()