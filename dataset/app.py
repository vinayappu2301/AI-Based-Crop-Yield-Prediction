import os
from flask import Flask, render_template, request
import joblib
import pandas as pd

# Find the main project folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Connect frontend folders
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# Load trained AI model
model = joblib.load(
    os.path.join(BASE_DIR, "dataset", "weather_crop_yield_model.pkl")
)

# Load crop and weather dataset
data = pd.read_csv(
    os.path.join(BASE_DIR, "dataset", "combined_crop_weather.csv")
)

crops = sorted(data["Crop"].unique())
districts = sorted(data["District"].unique())
# Calculate historical average weather for each district
weather_data = (
    data.groupby("District")[[
        "Rainfall_mm",
        "Temperature_C",
        "Humidity_percent"
    ]]
    .mean()
    .round(2)
    .to_dict(orient="index")
)


@app.route("/")
def home():
    return render_template(
        "index.html",
        crops=crops,
        districts=districts,
        weather_data=weather_data
    )


@app.route("/predict", methods=["POST"])
def predict():

    crop = request.form["Crop"]
    district = request.form["District"]
    year = int(request.form["Year"])

   # Get automatic weather values for selected district
    weather = weather_data[district]

    rainfall = float(weather["Rainfall_mm"])
    temperature = float(weather["Temperature_C"])
    humidity = float(weather["Humidity_percent"])

    area = float(request.form["Area"])
    if area <= 0:
        return "Please enter a cultivated area greater than zero."

    if rainfall < 0 or not 0 <= humidity <= 100:
        return "Please enter valid weather values."

    input_data = pd.DataFrame([{
        "Crop": crop,
        "District": district,
        "Year": year,
        "Rainfall_mm": rainfall,
        "Temperature_C": temperature,
        "Humidity_percent": humidity
    }])

    # Predict crop yield
    predicted_yield = float(model.predict(input_data)[0])

    # Calculate total production
    total_production = predicted_yield * area

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Prediction Result</title>
        <link rel="stylesheet" href="/static/style.css">

        <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    </head>

    <body>
        <div class="container">
        <h2>Project Abstract</h2>
<p>
This project predicts crop yield in Karnataka using
Machine Learning and weather data such as rainfall,
temperature and humidity. It helps farmers estimate
crop production and make better farming decisions.
</p>

<h2>Technologies Used</h2>

<h3>Frontend</h3>
<ul>
    <li>HTML</li>
    <li>CSS</li>
    <li>JavaScript</li>
    <li>Chart.js</li>
</ul>

<h3>Backend</h3>
<ul>
    <li>Python</li>
    <li>Flask</li>
    <li>Pandas</li>
    <li>Scikit-learn</li>
    <li>Random Forest Regression</li>
</ul>

            <h1>Crop Yield Prediction Result</h1>

            <h2>{crop}</h2>

            <p>District: {district}</p>
            <p>Year: {year}</p>
            <p>Expected Rainfall: {rainfall} mm</p>
            <p>Expected Temperature: {temperature} °C</p>
            <p>Expected Humidity: {humidity} %</p>
            <p>Planned Cultivated Area: {area} hectares</p>

            <h2>Predicted Yield</h2>

            <h1>{predicted_yield:.2f}</h1>

            <p>Tonnes per hectare</p>

            <p>
                This indicates the estimated crop yield
                for each hectare of land.
            </p>

            <h2>Estimated Total Production</h2>

            <h1>{total_production:.2f}</h1>

            <p>Tonnes</p>

            <p>
                This is the estimated total crop production
                from your planned cultivated area.
            </p>

            <h2>Crop Yield Visualization</h2>

            <canvas id="yieldChart"></canvas>

            <br><br>

            <a href="/">Go Back</a>

        </div>

        <script>
        const ctx = document.getElementById('yieldChart');

        new Chart(ctx, {{
            type: 'bar',

            data: {{
                labels: ['Estimated Total Production'],

                datasets: [{{
                    label: 'Production (Tonnes)',
                    data: [{total_production:.2f}]
                }}]
            }},

            options: {{
                responsive: true,

                scales: {{
                    y: {{
                        beginAtZero: true,

                        title: {{
                            display: true,
                            text: 'Production (Tonnes)'
                        }}
                    }}
                }}
            }}
        }});
        </script>

    </body>
    </html>
    """


if __name__ == "__main__":
    app.run(debug=True)
