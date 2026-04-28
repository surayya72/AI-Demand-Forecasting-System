import gradio as gr
import joblib
import pandas as pd

# Load model and files

model = joblib.load("demand_forecasting_model.pkl")
le = joblib.load("label_encoder.pkl")
FEATURE_COLS = joblib.load("features.pkl")

DEFAULT_VALUES = {
'Store': 1,
'Temperature': 25,
'Fuel_Price': 3.5,
'CPI': 200,
'Unemployment': 7
}

def predict(dept, year, month, day):
try:
if dept not in le.classes_:
return "Invalid Department", "", ""

```
    dept_encoded = le.transform([dept])[0]

    input_data = pd.DataFrame([{
        'Store': DEFAULT_VALUES['Store'],
        'Dept_Encoded': dept_encoded,
        'Temperature': DEFAULT_VALUES['Temperature'],
        'Fuel_Price': DEFAULT_VALUES['Fuel_Price'],
        'CPI': DEFAULT_VALUES['CPI'],
        'Unemployment': DEFAULT_VALUES['Unemployment'],
        'month': int(month),
        'week': pd.to_datetime(f"{int(year)}-{int(month)}-{int(day)}").isocalendar().week
    }])

    pred = model.predict(input_data)[0]

    if pred > 20000:
        demand = "🔥 High Demand"
        recommendation = "Increase stock"
    elif pred < 8000:
        demand = "❄️ Low Demand"
        recommendation = "Reduce stock"
    else:
        demand = "⚖️ Medium Demand"
        recommendation = "Maintain stock"

    return f"₹ {pred:,.2f}", demand, recommendation

except Exception as e:
    return "Error", str(e), ""
```

with gr.Blocks() as demo:
gr.Markdown("# 🛒 AI Demand Forecasting")

```
dept = gr.Dropdown(choices=list(le.classes_), label="Department")
year = gr.Number(value=2027, label="Year")
month = gr.Number(value=1, label="Month")
day = gr.Number(value=1, label="Day")

btn = gr.Button("Predict")

out1 = gr.Textbox(label="Predicted Sales")
out2 = gr.Textbox(label="Demand Level")
out3 = gr.Textbox(label="Recommendation")

btn.click(predict, inputs=[dept, year, month, day], outputs=[out1, out2, out3])
```

demo.launch()
