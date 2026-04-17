import pickle
import pandas as pd

model = pickle.load(open("model.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))
print(encoders["trip_category"].classes_)
print(encoders["vehicle_type"].classes_)
print(encoders["fuel_type"].classes_)
print(encoders["efficiency_band"].classes_)

# Sample input
data = pd.DataFrame([{
    "vehicle_type": encoders["vehicle_type"].transform(["SUV"])[0],
    "fuel_type": encoders["fuel_type"].transform(["Petrol"])[0],
   "trip_category": encoders["trip_category"].transform(["Short (<50 km)"])[0],
    "distance_km": 50,
    "trip_duration_hr": 1,
    "avg_speed_kmph": 50,
    "base_mileage_kmpl": 20,
    "mileage_delta_kmpl": -2,
    "fuel_consumed_L": 2.5,
    "fuel_cost_usd": 200,
    "cost_per_km_usd": 4,
    "co2_emissions_kg": 5,
    "co2_per_km": 0.1,
    "relative_efficiency": 0.8,
   "efficiency_band": encoders["efficiency_band"].transform(["Good"])[0]
}])

prediction = model.predict(data)

print("🚗 Predicted Mileage:", prediction[0])