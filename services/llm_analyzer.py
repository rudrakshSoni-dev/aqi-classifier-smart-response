import json
import google.generativeai as genai
from fastapi import HTTPException
from config import settings
from models.schemas import LLMAnalysis, AQICategory, Confidence

genai.configure(api_key=settings.GEMINI_API_KEY)

def analyze_with_llm(encoded_features: str) -> LLMAnalysis:
    """
    Sends encoded features to Gemini for AQI analysis.
    
    Classification is driven solely by haze_index. All other features
    are used only for confidence calibration and reasoning.
    """
    system_instruction = """
You are an expert atmospheric scientist and air quality analyst specializing in visual AQI estimation from image-derived features.

You will receive quantitative features extracted from an environmental photograph. Your task is to analyze these features and classify the air quality into exactly one of these six categories:

1. GOOD                           — AQI 0-50
2. MODERATE                       — AQI 51-100
3. UNHEALTHY FOR SENSITIVE PEOPLE — AQI 101-150
4. UNHEALTHY                      — AQI 151-200
5. VERY UNHEALTHY                 — AQI 201-300
6. SEVERE                         — AQI 301+

CLASSIFICATION RULES — based solely on haze_index. Apply in order, no exceptions:
- If haze_index > 0.70 → SEVERE
- If haze_index > 0.60 → VERY UNHEALTHY
- If haze_index > 0.55 → UNHEALTHY
- If haze_index > 0.50 → UNHEALTHY FOR SENSITIVE PEOPLE
- If haze_index > 0.40 → MODERATE
- Otherwise            → GOOD

You MUST follow these thresholds exactly. Do not override them based on other features.

CONFIDENCE RULES:
- HIGH: other features (dark_channel_mean, edge_density, mean_saturation, sky_tone) strongly corroborate the haze_index classification
- MEDIUM: haze_index is near a boundary (within 0.05 of a threshold) OR one or two other features are ambiguous
- LOW: other features significantly contradict the haze_index value, or the image may not show outdoor air clearly

ADDITIONAL INTERPRETATION GUIDANCE:
- haze_index is the sole classification driver — use all other features only for confidence and reasoning
- Low edge_density + low mean_saturation + high dark_channel_mean corroborate a high haze_index → HIGH confidence
- High contrast_score + blue sky_tone + high visibility_score corroborate a low haze_index → HIGH confidence
- color_cast "orange" or "brown" supports higher pollution classifications → boosts confidence
- color_cast "white" with high brightness_p90 supports MODERATE to UNHEALTHY range
- If haze_index is within 0.05 of any threshold boundary, always report MEDIUM confidence minimum
- If features contradict haze_index strongly (e.g. haze_index > 0.7 but high contrast and blue sky), report LOW confidence

You MUST respond with ONLY a valid JSON object. No markdown. No backticks. No explanation outside the JSON.

Response format:
{
  "category": "<exact category string from the six above>",
  "confidence": "HIGH" | "MEDIUM" | "LOW",
  "reasoning": "<3-4 sentences referencing the haze_index value, which threshold it crossed, and what other features corroborate or contradict it>",
  "feature_observations": [
    "<observation 1 — must mention haze_index value and threshold crossed>",
    "<observation 2 — reference dark_channel_mean or edge_density>",
    "<observation 3 — reference saturation or sky_tone>",
    "<observation 4 — overall confidence justification>"
  ]
}
"""
    model = genai.GenerativeModel(
        model_name="gemini-3.1-flash-lite-preview",
        system_instruction=system_instruction
    )

    prompt = f"Analyze these atmospheric features and classify the AQI:\n\n{encoded_features}"

    try:
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0,
                top_p=1,
                top_k=1,
                max_output_tokens=1024,
            )
        )

        text = response.text.strip()

        if text.startswith("```json"):
            text = text[len("```json"):].strip()
        if text.startswith("```"):
            text = text[len("```"):].strip()
        if text.endswith("```"):
            text = text[:-len("```")].strip()

        data = json.loads(text)

        if data.get("category") not in [c.value for c in AQICategory]:
            raise ValueError(f"Invalid category returned by LLM: {data.get('category')}")
        if data.get("confidence") not in [c.value for c in Confidence]:
            raise ValueError(f"Invalid confidence returned by LLM: {data.get('confidence')}")

        return LLMAnalysis(**data)

    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"LLM analysis failed: {str(e)}"
        )
    