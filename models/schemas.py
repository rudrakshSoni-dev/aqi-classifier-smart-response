from enum import Enum
from pydantic import BaseModel, Field
from pydantic import ConfigDict

class AQICategory(str, Enum):
    GOOD = "GOOD"
    MODERATE = "MODERATE"
    UNHEALTHY_SENSITIVE = "UNHEALTHY FOR SENSITIVE PEOPLE"
    UNHEALTHY = "UNHEALTHY"
    VERY_UNHEALTHY = "VERY UNHEALTHY"
    SEVERE = "SEVERE"

class Confidence(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"

class ImageFeatures(BaseModel):
    model_config = ConfigDict(use_enum_values=True)
    mean_r: float
    mean_g: float
    mean_b: float
    mean_hue: float
    mean_saturation: float
    mean_value: float
    contrast_score: float = Field(..., description="Laplacian variance")
    dark_channel_mean: float = Field(..., description="dark channel prior mean")
    edge_density: float = Field(..., description="Canny edge pixel ratio")
    brightness_p10: float = Field(..., description="10th percentile luminance")
    brightness_p50: float = Field(..., description="median luminance")
    brightness_p90: float = Field(..., description="90th percentile luminance")
    saturation_std: float = Field(..., description="std dev of saturation")
    visibility_score: float = Field(..., description="derived 0.0-1.0, higher = clearer")
    haze_index: float = Field(..., description="derived 0.0-1.0, higher = more haze")
    sky_tone: str
    color_cast: str

class LLMAnalysis(BaseModel):
    model_config = ConfigDict(use_enum_values=True)
    category: AQICategory
    confidence: Confidence
    reasoning: str
    feature_observations: list[str] = Field(..., description="bullet points the LLM noted about features")

class AQIResult(BaseModel):
    model_config = ConfigDict(use_enum_values=True)
    category: AQICategory
    confidence: Confidence
    aqi_range: str = Field(..., description='e.g. "0-50", "51-100" etc.')
    health_implication: str
    reasoning: str
    feature_observations: list[str]
    features: ImageFeatures
    llm_overridden: bool = Field(..., description="true if rule-based classifier overrode LLM")
    override_reason: str | None

class ErrorResponse(BaseModel):
    error: str
    detail: str
