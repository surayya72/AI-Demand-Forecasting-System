import gradio as gr
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import calendar

# ============================================================
# Load Model & Artifacts
# ============================================================
model    = joblib.load("demand_forecasting_model.pkl")
le       = joblib.load("label_encoder.pkl")
FEATURE_COLS = joblib.load("features.pkl")

# ============================================================
# Department Mapping
# ============================================================
dept_map = {
    1: "Electronics",   2: "Clothing",      3: "Grocery",
    4: "Furniture",     5: "Sports",         6: "Toys",
    7: "Beauty",        8: "Pharmacy",       9: "Automotive",
    10: "Home Decor",  11: "Footwear",      12: "Accessories",
    13: "Stationery",  14: "Appliances",    15: "Health Care",
    16: "Baby Products",17: "Pet Supplies", 18: "Books",
    19: "Music",       20: "Garden"
}
DEPT_NAMES = sorted(dept_map.values())

# ============================================================
# Default economic indicators (used for future-date predictions)
# ============================================================
DEFAULT_STORE       = 1
DEFAULT_TEMPERATURE = 60.0
DEFAULT_FUEL_PRICE  = 3.5
DEFAULT_CPI         = 210.0
DEFAULT_UNEMPLOYMENT= 7.5

# ============================================================
# Helper Functions
# ============================================================
def demand_level(value):
    if value > 30000:
        return "🔥 High Demand"
    elif value > 15000:
        return "⚡ Medium Demand"
    else:
        return "❄ Low Demand"

def get_recommendation(demand):
    if "High" in demand:
        return "📦 Increase inventory and ensure stock availability."
    elif "Medium" in demand:
        return "⚖ Maintain balanced inventory levels."
    else:
        return "📉 Consider promotions or reduce stock."

# ============================================================
# Prediction Logic
# ============================================================
def predict_sales(dept_name, year, month, day,
                  store, temperature, fuel_price, cpi, unemployment):
    try:
        date_input = pd.to_datetime(f"{int(year)}-{int(month):02d}-{int(day):02d}")
    except ValueError:
        return "Invalid Date", "", "Please select a valid calendar date.", "", None, None

    known = set(le.classes_)
    dept_encoded = le.transform([dept_name])[0] if dept_name in known else -1
    input_week   = int(date_input.isocalendar()[1])

    input_data = [[
        int(store),
        dept_encoded,
        float(temperature),
        float(fuel_price),
        float(cpi),
        float(unemployment),
        date_input.month,
        input_week
    ]]

    pred = float(model.predict(input_data)[0])
    pred = max(0, pred)

    demand         = demand_level(pred)
    recommendation = get_recommendation(demand)

    # ── Monthly trend chart ──────────────────────────────────
    # Simulated monthly averages using the model across months
    monthly_preds = []
    for m in range(1, 13):
        try:
            sample_date = pd.Timestamp(year=int(year), month=m, day=1)
        except Exception:
            sample_date = pd.Timestamp(year=2024, month=m, day=1)
        w = int(sample_date.isocalendar()[1])
        row = [[int(store), dept_encoded, float(temperature),
                float(fuel_price), float(cpi), float(unemployment), m, w]]
        monthly_preds.append(max(0, float(model.predict(row)[0])))

    month_labels = ['Jan','Feb','Mar','Apr','May','Jun',
                    'Jul','Aug','Sep','Oct','Nov','Dec']
    selected_k   = [v / 1000 for v in monthly_preds]

    # Compare with a "best department" (Electronics as reference)
    best_dept_name    = "Electronics"
    best_dept_encoded = le.transform([best_dept_name])[0] if best_dept_name in known else -1
    best_monthly_preds = []
    for m in range(1, 13):
        try:
            sample_date = pd.Timestamp(year=int(year), month=m, day=1)
        except Exception:
            sample_date = pd.Timestamp(year=2024, month=m, day=1)
        w = int(sample_date.isocalendar()[1])
        row = [[int(store), best_dept_encoded, float(temperature),
                float(fuel_price), float(cpi), float(unemployment), m, w]]
        best_monthly_preds.append(max(0, float(model.predict(row)[0])))
    best_k = [v / 1000 for v in best_monthly_preds]

    fig1, ax1 = plt.subplots(figsize=(9, 5))
    ax1.set_facecolor('white')
    ax1.grid(True, color='lightgrey', linewidth=0.7)
    ax1.set_axisbelow(True)
    x = np.arange(len(month_labels))
    ax1.plot(x, best_k, color='#FF8C00', linewidth=2.5, marker='o',
             markersize=8, markerfacecolor='#FFD700',
             markeredgecolor='#FF8C00', markeredgewidth=1.5,
             label=f'{best_dept_name} (Best)')
    ax1.plot(x, selected_k, color='#C2185B', linewidth=2.5, marker='o',
             markersize=8, markerfacecolor='#FF69B4',
             markeredgecolor='#C2185B', markeredgewidth=1.5,
             label=f'{dept_name} (Selected)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(month_labels, fontsize=11)
    ax1.set_ylabel("Predicted Weekly Sales (₹ thousands)", fontsize=11)
    ax1.set_title("Monthly Predicted Sales by Department",
                  fontsize=14, fontweight='bold', pad=12)
    ax1.set_ylim(bottom=0)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax1.legend(loc='upper right', fontsize=10, frameon=True,
               framealpha=1, edgecolor='grey', fancybox=False)
    plt.tight_layout()
    trend_plot = fig1
    plt.close(fig1)

    # ── Top 10 departments bar chart ─────────────────────────
    dept_preds = {}
    for d in DEPT_NAMES:
        enc = le.transform([d])[0] if d in known else -1
        row = [[int(store), enc, float(temperature),
                float(fuel_price), float(cpi), float(unemployment),
                date_input.month, input_week]]
        dept_preds[d] = max(0, float(model.predict(row)[0]))

    top10 = sorted(dept_preds.items(), key=lambda x: x[1], reverse=True)[:10]
    top10_names  = [t[0] for t in top10]
    top10_values = [t[1] for t in top10]
    colors = ['tomato' if d == dept_name else 'steelblue' for d in top10_names]

    fig2, ax2 = plt.subplots(figsize=(9, 5))
    bars = ax2.bar(top10_names, top10_values, color=colors,
                   edgecolor='white', linewidth=0.7)
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 200,
                 f"₹{h:,.0f}", ha='center', va='bottom',
                 fontsize=8, fontweight='bold')
    ax2.set_title("📊 Top 10 Departments — Predicted Weekly Sales\n",
                  fontsize=13, fontweight='bold')
    ax2.set_xlabel("Department")
    ax2.set_ylabel("Predicted Weekly Sales (₹)")
    plt.xticks(rotation=35, ha='right')
    plt.tight_layout()
    bar_plot = fig2
    plt.close(fig2)

    # Best overall department
    best_dept = top10_names[0]

    insight = f"""📊 Analysis Summary

Department  : {dept_name}
Date        : {date_input.date()}
Store       : {int(store)}

💰 Predicted Sales  : ₹{round(pred, 0):,}
📈 Demand Level     : {demand}

🏆 Best Performing Department: {best_dept}

💡 Recommendation:
{recommendation}
"""

    return (
        f"₹ {round(pred, 0):,}",
        demand,
        recommendation,
        insight,
        trend_plot,
        bar_plot,
        f"🏆 {best_dept}"
    )

# ============================================================
# Dynamic Day Update
# ============================================================
def update_days(year, month):
    max_day = calendar.monthrange(int(year), int(month))[1]
    return gr.Dropdown(choices=list(range(1, max_day + 1)), value=1)

# ============================================================
# Gradio UI
# ============================================================
years  = list(range(2010, 2036))
months = list(range(1, 13))

with gr.Blocks(title="AI Demand Forecasting") as demo:

    gr.Markdown("""
    # 🛒 AI Demand Forecasting
    ### Predict Future Sales • Analyze Trends • Smart Recommendations
    """)

    # ── Inputs ───────────────────────────────────────────────
    with gr.Row():
        dept_input = gr.Dropdown(
            choices=DEPT_NAMES,
            value=DEPT_NAMES[0],
            label="📦 Select Department"
        )

    with gr.Row():
        year_input = gr.Dropdown(
            choices=years, value=2027, label="📅 Year"
        )
        month_input = gr.Dropdown(
            choices=months, value=1, label="📅 Month"
        )
        day_input = gr.Dropdown(
            choices=list(range(1, 32)), value=1, label="📅 Day"
        )

    gr.Markdown("### ⚙️ Economic Indicators *(optional — adjust for accuracy)*")
    with gr.Row():
        store_input = gr.Number(value=DEFAULT_STORE,        label="🏪 Store Number")
        temp_input  = gr.Number(value=DEFAULT_TEMPERATURE,  label="🌡️ Temperature (°F)")
        fuel_input  = gr.Number(value=DEFAULT_FUEL_PRICE,   label="⛽ Fuel Price ($)")
    with gr.Row():
        cpi_input   = gr.Number(value=DEFAULT_CPI,          label="📊 CPI")
        unemp_input = gr.Number(value=DEFAULT_UNEMPLOYMENT, label="📉 Unemployment (%)")

    # Dynamic day update
    year_input.change(fn=update_days,  inputs=[year_input, month_input], outputs=day_input)
    month_input.change(fn=update_days, inputs=[year_input, month_input], outputs=day_input)

    analyze_btn = gr.Button("🚀 Analyze Demand", variant="primary")

    # ── Outputs ──────────────────────────────────────────────
    gr.Markdown("## 📊 Prediction Results")

    with gr.Row():
        sales_out      = gr.Textbox(label="💰 Predicted Weekly Sales")
        demand_out     = gr.Textbox(label="📈 Demand Level")

    recommendation_out = gr.Textbox(label="💡 Business Recommendation", lines=3)

    with gr.Tabs():
        with gr.Tab("📊 Business Insights"):
            insight_out = gr.Textbox(label="AI Insights", lines=12)
        with gr.Tab("📈 Monthly Trend Analysis"):
            trend_chart = gr.Plot(label="Department Trend Analysis")
        with gr.Tab("📊 Top Departments"):
            bar_chart   = gr.Plot(label="Top 10 Departments by Sales")
        with gr.Tab("🏆 Best Performer"):
            best_dept_out = gr.Textbox(label="Best Performing Department")

    # ── Button click ─────────────────────────────────────────
    analyze_btn.click(
        fn=predict_sales,
        inputs=[
            dept_input, year_input, month_input, day_input,
            store_input, temp_input, fuel_input, cpi_input, unemp_input
        ],
        outputs=[
            sales_out, demand_out, recommendation_out,
            insight_out, trend_chart, bar_chart, best_dept_out
        ]
    )

    gr.Markdown("""
    ---
    ⚡ **Features** — Future Weekly Sales Prediction • Demand Classification •
    Smart Business Recommendations • Monthly Trend Analysis •
    Top Department Comparison • Supports Predictions up to 2035
    """)

demo.launch()