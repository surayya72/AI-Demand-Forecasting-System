import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# Demand Classification
# -------------------------------
def demand_level(value):
    if value > 30000:
        return "🔥 High Demand"
    elif value > 15000:
        return "⚡ Medium Demand"
    return "❄ Low Demand"


def get_recommendation(demand):
    if "High" in demand:
        return "📦 Increase inventory and ensure stock availability."
    elif "Medium" in demand:
        return "⚖ Maintain balanced inventory levels."
    return "📉 Consider promotions or reduce stock."


# -------------------------------
# Main Prediction Function
# -------------------------------
def predict_dashboard(model, le, features, df, dept_name, year, month, day):

    # Convert date
    try:
        date_input = pd.to_datetime(f"{year}-{month:02d}-{day:02d}")
    except:
        return "Invalid Date", "", "Invalid date", "", None, None

    # Filter department data
    temp_df = df[df['Dept_Name'] == dept_name]
    if temp_df.empty:
        return "No Data", "", "Department not found", "", None, None

    row = temp_df.iloc[-1]

    # Encode department
    if dept_name in le.classes_:
        dept_encoded = le.transform([dept_name])[0]
    else:
        dept_encoded = -1

    week = int(date_input.isocalendar()[1])

    # Build input
    input_data = pd.DataFrame([{
        "Store": row["Store"],
        "Dept_Encoded": dept_encoded,
        "Temperature": row["Temperature"],
        "Fuel_Price": row["Fuel_Price"],
        "CPI": row["CPI"],
        "Unemployment": row["Unemployment"],
        "month": date_input.month,
        "week": week
    }])

    # Align features
    input_data = input_data[features]

    # Predict
    pred = max(0, float(model.predict(input_data)[0]))

    demand = demand_level(pred)
    recommendation = get_recommendation(demand)

    # -------------------------------
    # Plot 1: Monthly Trend
    # -------------------------------
    temp_df["month"] = temp_df["Date"].dt.month

    monthly_avg = (
        temp_df.groupby("month")["Weekly_Sales"]
        .mean()
        .reindex(range(1, 13), fill_value=0)
    )

    fig1, ax1 = plt.subplots()
    ax1.plot(monthly_avg.values)
    ax1.set_title("Monthly Trend")
    trend_plot = fig1
    plt.close(fig1)

    # -------------------------------
    # Plot 2: Top Departments
    # -------------------------------
    dept_avg = (
        df.groupby("Dept_Name")["Weekly_Sales"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    fig2, ax2 = plt.subplots()
    ax2.bar(dept_avg.index, dept_avg.values)
    ax2.set_title("Top Departments")
    plt.xticks(rotation=45)
    bar_plot = fig2
    plt.close(fig2)

    # Insight text
    insight = f"""
📊 Analysis Summary

Department: {dept_name}
Date: {date_input.date()}

💰 Predicted Sales: ₹{round(pred, 0):,}
📈 Demand Level: {demand}

💡 Recommendation:
{recommendation}
"""

    return (
        f"₹ {round(pred, 0):,}",
        demand,
        recommendation,
        insight,
        trend_plot,
        bar_plot
    )