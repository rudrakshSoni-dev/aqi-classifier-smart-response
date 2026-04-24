from models.schemas import AQICategory, LLMAnalysis, AQIResult, ImageFeatures

AQI_METADATA = {
    "GOOD": {
        "aqi_range": "0-50",
        "health_implication": "Air quality is satisfactory. Little or no risk."
    },
    "MODERATE": {
        "aqi_range": "51-100",
        "health_implication": "Acceptable air quality. Sensitive individuals may experience minor issues."
    },
    "UNHEALTHY FOR SENSITIVE PEOPLE": {
        "aqi_range": "101-150",
        "health_implication": "Sensitive groups may experience health effects. General public less likely affected."
    },
    "UNHEALTHY": {
        "aqi_range": "151-200",
        "health_implication": "Everyone may begin to experience health effects."
    },
    "VERY UNHEALTHY": {
        "aqi_range": "201-300",
        "health_implication": "Health alert: serious effects for everyone."
    },
    "SEVERE": {
        "aqi_range": "301+",
        "health_implication": "Health emergency. Entire population likely affected."
    }
}

SEVERITY_ORDER = {
    AQICategory.GOOD: 0,
    AQICategory.MODERATE: 1,
    AQICategory.UNHEALTHY_SENSITIVE: 2,
    AQICategory.UNHEALTHY: 3,
    AQICategory.VERY_UNHEALTHY: 4,
    AQICategory.SEVERE: 5
}

def rule_based_classify(features: dict) -> AQICategory:
    """
    Classifies AQI solely based on haze_index.
    
    haze_index is a weighted composite:
      (dark_channel_mean * 0.5) + ((1 - edge_density) * 0.3) + ((1 - mean_saturation) * 0.2)
    It already encodes the three most reliable atmospheric signals into one scalar.
    """
    haze_index = features.get('haze_index', 0.0)

    if haze_index > 0.70:  return AQICategory.SEVERE
    if haze_index > 0.60:  return AQICategory.VERY_UNHEALTHY
    if haze_index > 0.55:  return AQICategory.UNHEALTHY
    if haze_index > 0.50:  return AQICategory.UNHEALTHY_SENSITIVE
    if haze_index > 0.40:  return AQICategory.MODERATE
    return AQICategory.GOOD

def final_classify(llm_result: LLMAnalysis, features: dict, confidence_threshold: str) -> AQIResult:
    """
    Reconciles LLM analysis with rule-based classification.
    
    If the LLM's confidence is too low or if its result significantly
    deviates from the haze_index rule, the rule-based result takes precedence.
    """
    rule_category = rule_based_classify(features)
    llm_overridden = False
    override_reason = None

    # Condition A: LLM confidence is at or below the threshold
    if llm_result.confidence == confidence_threshold:
        llm_overridden = True
        override_reason = f"LLM confidence was {llm_result.confidence}, falling back to rule-based classification"

    # Condition B: LLM result and rule result differ by more than 1 severity step
    else:
        llm_severity = SEVERITY_ORDER[AQICategory(llm_result.category)]
        rule_severity = SEVERITY_ORDER[rule_category]
        if abs(llm_severity - rule_severity) > 1:
            llm_overridden = True
            override_reason = (
                f"LLM category ({llm_result.category}) differed from "
                f"rule-based ({rule_category.value}) by more than 1 severity step"
            )

    final_category = rule_category if llm_overridden else AQICategory(llm_result.category)
    metadata = AQI_METADATA[final_category.value]

    return AQIResult(
        category=final_category,
        confidence=llm_result.confidence,
        aqi_range=metadata["aqi_range"],
        health_implication=metadata["health_implication"],
        reasoning=llm_result.reasoning,
        feature_observations=llm_result.feature_observations,
        features=ImageFeatures(**features),
        llm_overridden=llm_overridden,
        override_reason=override_reason
    )