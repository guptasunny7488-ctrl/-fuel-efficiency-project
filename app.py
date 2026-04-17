import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt

# Load model
model = pickle.load(open("model.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))

# Page config
st.set_page_config(page_title="Fuel Efficiency App", layout="centered")

st.title("🚗 Car Fuel Efficiency & CO₂ Predictor")

# Load dataset for graph
df = pd.read_csv("cars_fuel_efficiency_clean.csv")

# Graph
st.subheader("📊 Mileage vs Speed")
fig, ax = plt.subplots()
ax.scatter(df["avg_speed_kmph"], df["actual_mileage_kmpl"])
ax.set_xlabel("Speed")
ax.set_ylabel("Mileage")
st.pyplot(fig)

# Inputs
vehicle_type = st.selectbox("Vehicle Type", encoders["vehicle_type"].classes_)
fuel_type = st.selectbox("Fuel Type", encoders["fuel_type"].classes_)
trip_category = st.selectbox("Trip Category", encoders["trip_category"].classes_)

distance = st.number_input("Distance (km)")
duration = st.number_input("Trip Duration (hr)")
speed = st.number_input("Average Speed (kmph)")

base_mileage = st.number_input("Base Mileage")
mileage_delta = st.number_input("Mileage Delta")

fuel_used = st.number_input("Fuel Consumed (L)")
fuel_cost = st.number_input("Fuel Cost")
cost_per_km = st.number_input("Cost per km")

co2 = st.number_input("CO2 Emission")
co2_km = st.number_input("CO2 per km")

efficiency = st.number_input("Relative Efficiency")
eff_band = st.selectbox("Efficiency Band", encoders["efficiency_band"].classes_)

# Predict
if st.button("Predict"):

    data = pd.DataFrame([{
        "vehicle_type": encoders["vehicle_type"].transform([vehicle_type])[0],
        "fuel_type": encoders["fuel_type"].transform([fuel_type])[0],
        "trip_category": encoders["trip_category"].transform([trip_category])[0],
        "distance_km": distance,
        "trip_duration_hr": duration,
        "avg_speed_kmph": speed,
        "base_mileage_kmpl": base_mileage,
        "mileage_delta_kmpl": mileage_delta,
        "fuel_consumed_L": fuel_used,
        "fuel_cost_usd": fuel_cost,
        "cost_per_km_usd": cost_per_km,
        "co2_emissions_kg": co2,
        "co2_per_km": co2_km,
        "relative_efficiency": efficiency,
        "efficiency_band": encoders["efficiency_band"].transform([eff_band])[0]
    }])

    prediction = model.predict(data)

    st.success(f"🚗 Predicted Mileage: {prediction[0]:.2f} kmpl")

# Insight
st.subheader("🌍 Insight")
st.write("Higher fuel consumption leads to higher CO₂ emissions.")