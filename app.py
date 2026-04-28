# app.py

import pickle
import calendar
import numpy as np
import pandas as pd
import gradio as gr
import matplotlib.pyplot as plt

# ============================================================
# Load Model and Required Files
# ============================================================

with open("demand_forecasting_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("department_encoder.pkl", "rb") as f:
    dept_encoder = pickle.load(f)

with open("feature_columns.pkl", "rb") as f:
    feature_columns = pickle.load(f)

# Optional dataset for analytics
df = pd.read_csv("Walmart.csv")
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

# Create department names if unavailable
if "Dept_Name" not in df.columns:
    df["Dept_Name"] = "Department " + df["Dept"].astype(str)

# ============================================================
# Prediction Function
# ============================================================

def predict_dashboard(dept, year, month, day):
    try:
        dept_encoded = dept_encoder.transform([dept])[0]

        input_data = pd.DataFrame([{
            "Department_Encoded": dept_encoded,
            "Year": year,
            "Month": month,
            "Day": day
        }])

        for col in feature_columns:
            if col not in input_data.columns:
                input_data[col] = 0

        input_data = input_data[feature_columns]

        prediction = model.predict(input_data)[0]

        # Demand Classification
        if prediction > 150000:
            demand_level = "High Demand"
            recommendation = (
                "Increase inventory immediately.\n"
                "Prepare additional staff.\n"
                "Launch promotional campaigns."
            )
        elif prediction > 75000:
            demand_level = "Moderate Demand"
            recommendation = (
                "Maintain optimal inventory.\n"
                "Monitor sales regularly.\n"
                "Prepare for fluctuations."
            )
        else:
            demand_level = "Low Demand"
            recommendation = (
                "Avoid overstocking.\n"
                "Focus on promotions.\n"
                "Optimize storage costs."
            )

        insights = (
            f"Predicted sales for {dept} on "
            f"{day:02d}-{month:02d}-{year} "
            f"is ${prediction:,.2f}.\n\n"
            f"Demand Level: {demand_level}\n\n"
            "This forecast helps optimize inventory, "
            "improve staffing, and maximize profitability."
        )

        # Monthly Trend Chart
        dept_data = df[df["Dept_Name"] == dept]
        monthly_sales = dept_data.groupby(
            dept_data["Date"].dt.month
        )["Weekly_Sales"].mean()

        fig1 = plt.figure(figsize=(8, 4))
        plt.plot(monthly_sales.index, monthly_sales.values, marker="o")
        plt.xlabel("Month")
        plt.ylabel("Average Sales")
        plt.title(f"{dept} - Monthly Sales Trend")
        plt.grid(True)

        # Top Departments Chart
        top_departments = (
            df.groupby("Dept_Name")["Weekly_Sales"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
        )

        fig2 = plt.figure(figsize=(10, 5))
        top_departments.plot(kind="bar")
        plt.xlabel("Department")
        plt.ylabel("Average Sales")
        plt.title("Top 10 Departments by Sales")
        plt.xticks(rotation=45)

        return (
            f"${prediction:,.2f}",
            demand_level,
            recommendation,
            insights,
            fig1,
            fig2
        )

    except Exception as e:
        error_message = f"Error: {str(e)}"
        return (
            error_message,
            error_message,
            error_message,
            error_message,
            None,
            None
        )

# ============================================================
# UI Configuration
# ============================================================

years = list(range(df["Date"].dt.year.min(), 2036))
months = list(range(1, 13))

with gr.Blocks(
    title="AI Demand Forecasting",
    css="""
    .gr-button-primary {
        background: #6b7280 !important;
        border: 1px solid #4b5563 !important;
        color: white !important;
        font-weight: 600 !important;
    }

    .gr-button-primary:hover {
        background: #4b5563 !important;
        border: 1px solid #374151 !important;
    }
    """
) as demo:

    gr.Markdown("""
    # 🛒 AI Demand Forecasting
    ### Predict Future Sales • Analyze Trends • Smart Recommendations
    """)

    with gr.Row():
        dept_input = gr.Dropdown(
            choices=sorted(df["Dept_Name"].unique()),
            label="📦 Select Department",
            value=sorted(df["Dept_Name"].unique())[0]
        )

    with gr.Row():
        year_input = gr.Dropdown(
            choices=years,
            value=2027,
            label="📅 Year"
        )

        month_input = gr.Dropdown(
            choices=months,
            value=1,
            label="📅 Month"
        )

        day_input = gr.Dropdown(
            choices=list(range(1, 32)),
            value=1,
            label="📅 Day"
        )

    def update_days(year, month):
        max_day = calendar.monthrange(int(year), int(month))[1]
        return gr.Dropdown(
            choices=list(range(1, max_day + 1)),
            value=1
        )

    year_input.change(
        fn=update_days,
        inputs=[year_input, month_input],
        outputs=day_input
    )

    month_input.change(
        fn=update_days,
        inputs=[year_input, month_input],
        outputs=day_input
    )

    analyze_btn = gr.Button(
        "🚀 Analyze Demand",
        variant="primary"
    )

    gr.Markdown("## 📊 Prediction Results")

    with gr.Row():
        sales_out = gr.Textbox(label="💰 Predicted Weekly Sales")
        demand_out = gr.Textbox(label="📈 Demand Level")

    recommendation_out = gr.Textbox(
        label="💡 Business Recommendation",
        lines=10
    )

    with gr.Tabs():

        with gr.Tab("📊 Business Insights"):
            insight_out = gr.Textbox(
                label="AI Insights",
                lines=10
            )

        with gr.Tab("📈 Monthly Trend Analysis"):
            trend_chart = gr.Plot()

        with gr.Tab("📊 Top Departments"):
            bar_chart = gr.Plot()

        with gr.Tab("🏆 Best Performer"):
            best_dept_out = gr.Textbox(
                label="Best Performing Department"
            )

    def full_dashboard(dept, year, month, day):
        sales_val, demand_val, rec_val, insight_val, trend_fig, bar_fig = (
            predict_dashboard(
                dept,
                int(year),
                int(month),
                int(day)
            )
        )

        best_dept = (
            df.groupby("Dept_Name")["Weekly_Sales"]
            .mean()
            .idxmax()
        )

        return (
            sales_val,
            demand_val,
            rec_val,
            insight_val,
            trend_fig,
            bar_fig,
            f"🏆 {best_dept}"
        )

    analyze_btn.click(
        fn=full_dashboard,
        inputs=[
            dept_input,
            year_input,
            month_input,
            day_input
        ],
        outputs=[
            sales_out,
            demand_out,
            recommendation_out,
            insight_out,
            trend_chart,
            bar_chart,
            best_dept_out
        ]
    )

    gr.Markdown("""
    ---
    ⚡ **Features**
    - Future Weekly Sales Prediction
    - Demand Classification
    - Smart Business Recommendations
    - Monthly Trend Analysis
    - Top Department Comparison
    - Best Performing Department
    - Supports Predictions up to 2035
    """)

# Hugging Face Compatible Launch
demo.launch()