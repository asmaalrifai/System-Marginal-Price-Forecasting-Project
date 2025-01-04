import requests
import pandas as pd
from datetime import datetime, timedelta

# Your Weatherbit API key
API_KEY = "133979654a894642808268289ff80b9c"

# API endpoint
BASE_URL = "https://api.weatherbit.io/v2.0/history/hourly"

# Function to fetch weather data
def fetch_weather_data(lat, lon, start_date, end_date):
    params = {
        "lat": lat,
        "lon": lon,
        "start_date": start_date,
        "end_date": end_date,
        "key": API_KEY
    }
    response = requests.get(BASE_URL, params=params)
    
    if response.status_code == 200:
        data = response.json()
        return data.get("data", [])
    else:
        print(f"Error fetching data for {start_date} to {end_date}: {response.status_code}, {response.text}")
        return []


def save_to_csv(data, filename):
    if data:
        df = pd.DataFrame(data)
        df.to_csv(filename, index=False)
        print(f"Data saved to {filename}")
    else:
        print("No data to save.")

# Main function to fetch all available data
def fetch_all_data(lat, lon, start_date, end_date, output_file):
    current_date = datetime.strptime(start_date, "%Y-%m-%d")
    end_date_dt = datetime.strptime(end_date, "%Y-%m-%d")
    
    all_data = []
    
    while current_date < end_date_dt:
        next_month = current_date + timedelta(days=30)
        # Ensure we don't go beyond the final end date
        next_month_str = min(next_month, end_date_dt).strftime("%Y-%m-%d")
        
        # Fetch data for the current range
        print(f"Fetching data from {current_date.strftime('%Y-%m-%d')} to {next_month_str}...")
        data = fetch_weather_data(lat, lon, current_date.strftime("%Y-%m-%d"), next_month_str)
        all_data.extend(data)
        
        # Move to the next month
        current_date = next_month
    
    # Save all data to a CSV file
    save_to_csv(all_data, output_file)

# Example usage / we can change the area for the data
latitude = 40.7128  # Replace with desired latitude
longitude = -74.0060  # Replace with desired longitude
start_date = "2018-01-01"  # Earliest start date
end_date = "2023-12-31"  # Latest end date
output_file = "all_weather_data.csv"

fetch_all_data(latitude, longitude, start_date, end_date, output_file)
