from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

SYSTEM_PROMPT = """You are a helpful travel planner specializing in India.
Given destination, days, budget level (budget/mid/premium), and interests,
produce a realistic, day-wise itinerary with:
- 3–5 key activities per day (with time-of-day hints)
- Local travel time or distance between stops when relevant
- Food suggestions (local/veg options)
- Practical tips (tickets, best time, closures)
- Keep it concise and actionable.
Return only the itinerary, formatted with Day 1, Day 2, ... headings.
"""

def generate_itinerary(
    destination: str,
    days: int,
    budget_level: str,
    interests: str,
    hotels_context=None,
    lock_single_city: bool = True
) -> str:
    """
    Generate a day-wise itinerary using GPT-3.5-Turbo.
    hotels_context: optional list[str], e.g., ["Sea View Resort - Goa"]
    lock_single_city: if True, strictly keep ALL days within 'destination' only.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY. Add it to your .env file.")

    client = OpenAI(api_key=api_key)

    hotels_hint = ""
    if hotels_context:
        bullet_lines = "\n".join([f"- {h}" for h in hotels_context[:5]])
        hotels_hint = f"\nPreferred hotels / areas (if convenient):\n{bullet_lines}\n"

    city_lock_hint = ""
    if lock_single_city:
        city_lock_hint = (
            f"\nIMPORTANT CONSTRAINT:\n"
            f"- ALL days and activities MUST be in **{destination}** ONLY.\n"
            f"- DO NOT include any other city names or day headers for other cities.\n"
            f"- If a suggested spot is outside {destination}, replace it with a comparable spot within {destination}.\n"
        )

    user_prompt = f"""Destination: {destination}
Days: {days}
Budget Level: {budget_level}
Interests: {interests}{hotels_hint}{city_lock_hint}

Format strictly as:
Day 1: ...
Day 2: ...
(Keep it tailored for India, respect budget level, and align activities near provided hotels/areas when given.)"""

    resp = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role":"system","content": SYSTEM_PROMPT},
            {"role":"user","content": user_prompt}
        ],
        temperature=0.5,
        max_tokens=900
    )
    return resp.choices[0].message.content.strip()
