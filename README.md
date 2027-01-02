# llm-calls

Gemini API weather tool example using Open-Meteo and Pydantic structured output.

## Setup

1. Activate the virtual environment and install dependencies (already set up in `.venv`):
   ```bash
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Set your Gemini API key in `.env` (already ignored by `.gitignore`):
   ```env
   GEMINI_API_KEY=your_actual_api_key
   ```

## Usage

Pick a random city via the model:
```bash
python3 weather_agent.py
```

Or specify a city:
```bash
python3 weather_agent.py "San Francisco"
```

### Travel Itinerary (Pydantic Structured Output)
Generate a random travel itinerary with no input:
```bash
python3 travel_itinerary.py
```

### Expected Output Schema
```json
{
  "city": "San Francisco",
  "temperature_c": 16.4,
  "condition": "Partly cloudy",
  "humidity": 68,
  "weather_summary": "Mild and partly cloudy in San Francisco at 16.4°C with 68% humidity."
}
```
