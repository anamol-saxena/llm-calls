"""Gemini-powered weather lookup using Open-Meteo as a function-calling tool."""

import os
import sys
from typing import Any

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# WMO Weather interpretation codes (https://open-meteo.com/en/docs)
WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


class WeatherReport(BaseModel):
    """Structured weather response returned by the Gemini model."""

    city: str = Field(description="Name of the city")
    temperature_c: float = Field(description="Current temperature in Celsius")
    condition: str = Field(description="Current weather condition description")
    humidity: int = Field(description="Relative humidity percentage (0-100)")
    weather_summary: str = Field(
        description="Concise human-friendly summary of the current weather"
    )


def get_weather(city: str) -> dict[str, Any]:
    """Fetch current weather for a city using the Open-Meteo API.

    Args:
        city: Name of the city to look up.

    Returns:
        Dictionary with temperature_c (float), condition (str), and humidity (int).
    """
    with httpx.Client(timeout=10.0) as http:
        geo_resp = http.get(
            GEOCODING_URL,
            params={"name": city, "count": 1, "language": "en", "format": "json"},
        )
        geo_resp.raise_for_status()
        results = geo_resp.json().get("results")
        if not results:
            raise ValueError(f"Could not find coordinates for city: {city!r}")

        location = results[0]
        forecast_resp = http.get(
            FORECAST_URL,
            params={
                "latitude": location["latitude"],
                "longitude": location["longitude"],
                "current": "temperature_2m,relative_humidity_2m,weather_code",
            },
        )
        forecast_resp.raise_for_status()
        current = forecast_resp.json()["current"]

    weather_code = int(current["weather_code"])
    return {
        "temperature_c": float(current["temperature_2m"]),
        "condition": WMO_WEATHER_CODES.get(weather_code, f"Weather code {weather_code}"),
        "humidity": int(current["relative_humidity_2m"]),
    }


def get_weather_report(city_query: str | None = None) -> WeatherReport:
    """Ask Gemini to fetch weather via the get_weather tool and return structured output.

    If city_query is None, the model picks a random city using its own knowledge.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add your key to the .env file."
        )

    client = genai.Client(api_key=api_key)
    if city_query:
        prompt = (
            f"Get the current weather for {city_query} using the get_weather tool, "
            "then return the structured weather report."
        )
    else:
        prompt = (
            "Pick a random real city anywhere in the world using your own knowledge "
            "(vary your choice each time, not just Tokyo or London), call the "
            "get_weather tool for that city, and then return the structured weather report."
        )

    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    ]

    # Step 1: Let Gemini invoke the get_weather tool.
    tool_response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            tools=[get_weather],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
            temperature=1.0 if city_query is None else None,
        ),
    )

    if tool_response.candidates:
        contents.append(tool_response.candidates[0].content)

    if tool_response.function_calls:
        tool_parts: list[types.Part] = []
        for call in tool_response.function_calls:
            if call.name == "get_weather":
                result = get_weather(**call.args)
            else:
                result = {"error": f"Unknown tool: {call.name}"}
            tool_parts.append(
                types.Part.from_function_response(name=call.name, response=result)
            )
        contents.append(types.Content(role="user", parts=tool_parts))

    # Step 2: Request the final structured JSON output matching WeatherReport.
    final_response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=WeatherReport,
        ),
    )

    return WeatherReport.model_validate_json(final_response.text)


if __name__ == "__main__":
    target_city = " ".join(sys.argv[1:]).strip() or None
    report = get_weather_report(target_city)
    print(report.model_dump_json(indent=2))
