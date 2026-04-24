def encode_features(features: dict) -> str:
    """
    Formats the extracted features into a multi-line string for LLM analysis.
    """
    return f"""
=== ATMOSPHERIC IMAGE FEATURES FOR AQI ANALYSIS ===

[RGB CHANNELS]
Mean Red:   {features['mean_r']}   (higher red/lower blue often indicates pollution)
Mean Green: {features['mean_g']}
Mean Blue:  {features['mean_b']}   (clear sky has higher blue values)

[HSV COLOR SPACE]
Mean Hue:        {features['mean_hue']:.4f}  (normalized 0-1, 0=red, 0.33=green, 0.67=blue)
Mean Saturation: {features['mean_saturation']:.4f}  (low saturation = washed out / hazy)
Mean Value:      {features['mean_value']:.4f}
Saturation StdDev: {features['saturation_std']:.4f}

[SHARPNESS & CLARITY]
Contrast Score (Laplacian Variance): {features['contrast_score']:.4f}
  → <10: very blurry/hazy, 10-30: moderate, 30-80: clear, >80: very clear
Edge Density (Canny ratio): {features['edge_density']:.4f}
  → <0.05: almost no detail (heavy haze), 0.05-0.15: moderate, >0.15: clear

[HAZE DETECTION]
Dark Channel Mean: {features['dark_channel_mean']:.4f}
  → <0.2: clear air, 0.2-0.4: light haze, 0.4-0.6: moderate haze, 0.6-0.8: heavy haze, >0.8: severe haze

[LUMINANCE DISTRIBUTION]
Brightness P10: {features['brightness_p10']:.4f}  (dark areas)
Brightness P50: {features['brightness_p50']:.4f}  (median brightness)
Brightness P90: {features['brightness_p90']:.4f}  (bright areas — high P90 with low saturation = white haze)

[DERIVED SCORES]
Visibility Score: {features['visibility_score']:.4f}  (0=no visibility, 1=perfect clarity)
Haze Index:       {features['haze_index']:.4f}        (0=no haze, 1=extreme haze)

[QUALITATIVE]
Sky Tone:   {features['sky_tone']}
Color Cast: {features['color_cast']}
""".strip()
