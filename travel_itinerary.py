"""Generate a structured travel itinerary in JSON using Gemini and Pydantic."""

import logging
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")


class DayPlan(BaseModel):
    """Activities scheduled for a single day of the trip."""

    day: int = Field(description="Day number of the trip, starting at 1")
    activities: list[str] = Field(description="Planned activities for this day")


class TravelItinerary(BaseModel):
    """Fixed structured output schema for a travel itinerary."""

    destination: str = Field(description="Destination city (and country)")
    trip_duration_days: int = Field(description="Total number of days for the trip")
    budget_category: str = Field(
        description="Budget tier for the trip (e.g., Budget, Mid-range, Luxury)"
    )
    top_attractions: list[str] = Field(
        description="Must-see attractions at the destination"
    )
    daily_plan: list[DayPlan] = Field(
        description="Day-by-day itinerary matching trip_duration_days"
    )


def generate_random_itinerary() -> TravelItinerary:
    """Ask Gemini to pick a random source & destination city and return a structured itinerary."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add your key to the .env file."
        )

    client = genai.Client(api_key=api_key)
    prompt = (
        "Using your own knowledge, pick a random source city and a random "
        "destination city anywhere in the world (vary your choices each time). "
        "Create a realistic travel itinerary for a trip from that source city to "
        "that destination city, and return the result strictly matching the "
        "provided JSON schema."
    )

    logger.info("Generating random travel itinerary using model=%s", GEMINI_MODEL)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TravelItinerary,
            temperature=1.0,
        ),
    )

    itinerary = TravelItinerary.model_validate_json(response.text)
    logger.info(
        "Generated %d-day itinerary for destination=%r (%s)",
        itinerary.trip_duration_days,
        itinerary.destination,
        itinerary.budget_category,
    )
    return itinerary


if __name__ == "__main__":
    result = generate_random_itinerary()
    print(result.model_dump_json(indent=2))
