import gradio as gr
import joblib
import pandas as pd

# ================================

# Load Saved Files

# ================================

model = joblib.load("demand_forecasting_model.pkl")
le = joblib.load("label_encoder.pkl")
FEATURE_COLS = joblib.load("features.pkl")

# Default values (since no dataset at runtime)

DEFAULT_VALUES = {
'Store': 1,
'Temperature': 25,
'Fuel_Price': 3.5,
'CPI': 200,
'Unemployment': 7
}

# ================================

# Prediction Function

# ================================

def predict(dept, year, month, day):
try:
# Validate department
if dept not in le.classes_:
return "Invalid Department", "", ""

```
    # Encode department
    dept_encoded = le.transform([dept])[0]

    # Convert date
    input_date = pd.to_datetime(f"{int(year)}-{int(month)}-{int(day)}")

    # Create input dataframe
    input_data = pd.DataFrame([{
        'Store': DEFAULT_VALUES['Store'],
        'Dept_Encoded': dept_encoded,
        'Temperature': DEFAULT_VALUES['Temperature'],
        'Fuel_Price': DEFAULT_VALUES['Fuel_Price'],
        'CPI': DEFAULT_VALUES['CPI'],
        'Unemployment': DEFAULT_VALUES['Unemployment'],
        'month': input_date.month,
        'week': input_date.isocalendar().week
    }])

    # Prediction
    prediction = model.predict(input_data)[0]

    # Demand classification
    if prediction > 20000:
        demand = "🔥 High Demand"
        recommendation = "Increase stock levels"
    elif prediction < 8000:
        demand = "❄️ Low Demand"
        recommendation = "Reduce stock / offer discounts"
    else:
        demand = "⚖️ Medium Demand"
        recommendation = "Maintain normal inventory"

    return f"₹ {prediction:,.2f}", demand, recommendation

except Exception as e:
    return "Error", str(e), ""
```

# ================================

# Gradio UI

# ================================

with gr.Blocks() as demo:
gr.Markdown("# 🛒 AI Demand Forecasting System")

```
dept = gr.Dropdown(
    choices=list(le.classes_),
    label="Select Department"
)

year = gr.Number(value=2027, label="Year")
month = gr.Number(value=1, label="Month")
day = gr.Number(value=1, label="Day")

predict_btn = gr.Button("🚀 Predict Demand")

sales_output = gr.Textbox(label="Predicted Sales")
demand_output = gr.Textbox(label="Demand Level")
recommendation_output = gr.Textbox(label="Recommendation")

predict_btn.click(
    fn=predict,
    inputs=[dept, year, month, day],
    outputs=[sales_output, demand_output, recommendation_output]
)
```

# Launch app

demo.launch()
