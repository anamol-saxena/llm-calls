# llm-calls

Gemini API weather tool example using Open-Meteo and Pydantic structured output.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Set your Gemini API key in `.env` (already ignored by `.gitignore`):
   ```env
   GEMINI_API_KEY=your_actual_api_key
   ```

## Usage

```bash
python weather_agent.py "San Francisco"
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
