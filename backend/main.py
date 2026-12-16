
from pathlib import Path
from datetime import date
import calendar
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from model import load_artifacts


# Project paths
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
DATASET_PATH = PROJECT_DIR / "walmart_dataset.csv"

# Load dataset
df = pd.read_csv(DATASET_PATH)
df["Date"] = pd.to_datetime(df["Date"])
df["Dept_Name"] = df["Dept"].map({
    1: "Electronics", 2: "Clothing", 3: "Grocery",
    4: "Furniture", 5: "Sports", 6: "Toys",
    7: "Beauty", 8: "Pharmacy", 9: "Automotive",
    10: "Home Decor", 11: "Footwear", 12: "Accessories",
    13: "Stationery", 14: "Appliances", 15: "Health Care",
    16: "Baby Products", 17: "Pet Supplies", 18: "Books",
    19: "Music", 20: "Garden"
}).fillna("Other")

# Load model
model, le, features = load_artifacts()

app = FastAPI(
    title="AI Demand Forecasting API",
    description="Demand Forecasting System",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    department: str
    year: int
    month: int
    day: int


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


@app.get("/")
def home():
    return {"message": "AI Demand Forecasting API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/api/departments")
def get_departments():
    return {
        "departments": sorted(df["Dept_Name"].unique().tolist()),
        "years": list(range(int(df["Date"].dt.year.min()), 2036)),
        "months": list(range(1, 13))
    }


@app.post("/api/predict")
def predict(request: PredictionRequest):
    try:
        date_input = date(request.year, request.month, request.day)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date")

    dept_name = request.department
    temp_df = df[df["Dept_Name"] == dept_name].copy()

    if temp_df.empty:
        raise HTTPException(status_code=404, detail="Department not found")

    row = temp_df.sort_values("Date").iloc[-1]

    if dept_name in le.classes_:
        dept_encoded = int(le.transform([dept_name])[0])
    else:
        dept_encoded = -1

    week = date_input.isocalendar()[1]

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

    input_data = input_data[features]
    prediction = max(0, float(model.predict(input_data)[0]))

    demand = demand_level(prediction)
    recommendation = get_recommendation(demand)

    best_dept = (
        df.groupby("Dept_Name")["Weekly_Sales"]
        .mean().idxmax()
    )

    best_df = df[df["Dept_Name"] == best_dept]
    months = list(range(1, 13))

    selected_monthly = (
        temp_df.groupby(temp_df["Date"].dt.month)["Weekly_Sales"]
        .mean().reindex(months, fill_value=0)
    )

    best_monthly = (
        best_df.groupby(best_df["Date"].dt.month)["Weekly_Sales"]
        .mean().reindex(months, fill_value=0)
    )

    trend_data = [
        {
            "month": calendar.month_abbr[m],
            "selectedDepartment": float(selected_monthly.loc[m]),
            "bestDepartment": float(best_monthly.loc[m])
        }
        for m in months
    ]

    dept_avg = (
        df.groupby("Dept_Name")["Weekly_Sales"]
        .mean().sort_values(ascending=False).head(10)
    )

    top_departments = [
        {
            "department": name,
            "averageSales": float(value),
            "selected": name == dept_name
        }
        for name, value in dept_avg.items()
    ]

    return {
        "predictedSales": round(prediction, 2),
        "demandLevel": demand,
        "recommendation": recommendation,
        "insight": {
            "department": dept_name,
            "date": date_input.isoformat(),
            "predictedSales": round(prediction, 2),
            "demandLevel": demand,
            "recommendation": recommendation,
            "bestDepartment": best_dept
        },
        "trendData": trend_data,
        "topDepartments": top_departments,
        "bestDepartment": best_dept
    }
