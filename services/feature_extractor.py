import cv2
import numpy as np
from PIL import Image
from scipy import stats

def extract_features(cv2_bgr: np.ndarray) -> dict:
    """
    Extracts atmospheric and color features from an image for AQI analysis.
    
    Computes:
    - RGB Stats
    - HSV Stats (normalized)
    - Contrast Score (Laplacian Variance)
    - Dark Channel Prior
    - Edge Density (Canny)
    - Brightness Percentiles
    - Visibility Score (derived)
    - Haze Index (derived)
    - Sky Tone Classification
    - Color Cast Classification
    """
    # RGB Stats
    rgb = cv2.cvtColor(cv2_bgr, cv2.COLOR_BGR2RGB)
    mean_r, mean_g, mean_b = np.mean(rgb, axis=(0, 1))
    
    # HSV Stats
    hsv = cv2.cvtColor(cv2_bgr, cv2.COLOR_BGR2HSV).astype(float)
    # OpenCV HSV: H in [0,180], S in [0,255], V in [0,255]
    hsv[:, :, 0] /= 180.0
    hsv[:, :, 1] /= 255.0
    hsv[:, :, 2] /= 255.0
    mean_hue, mean_saturation, mean_value = np.mean(hsv, axis=(0, 1))
    saturation_std = np.std(hsv[:, :, 1])
    
    # Contrast Score (Laplacian Variance)
    gray = cv2.cvtColor(cv2_bgr, cv2.COLOR_BGR2GRAY)
    contrast_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    # Dark Channel Prior
    # For each pixel, take the minimum across R, G, B channels
    min_img = np.min(cv2_bgr, axis=2)
    # Apply cv2.erode with a 15x15 rectangular kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dark_channel = cv2.erode(min_img, kernel)
    dark_channel_mean = np.mean(dark_channel) / 255.0
    
    # Edge Density
    # Apply Gaussian blur (5,5) sigma=1
    blurred = cv2.GaussianBlur(gray, (5, 5), 1)
    # Apply cv2.Canny with thresholds (50, 150)
    edges = cv2.Canny(blurred, 50, 150)
    edge_density = np.count_nonzero(edges) / edges.size
    
    # Brightness Percentiles
    pixels = gray.flatten() / 255.0
    brightness_p10 = np.percentile(pixels, 10)
    brightness_p50 = np.percentile(pixels, 50)
    brightness_p90 = np.percentile(pixels, 90)
    
    # Visibility Score (derived)
    visibility_score = (edge_density * 0.4) + ((1 - dark_channel_mean) * 0.4) + (mean_saturation * 0.2)
    visibility_score = np.clip(visibility_score, 0.0, 1.0)
    
    # Haze Index (derived)
    haze_index = (dark_channel_mean * 0.5) + ((1 - edge_density) * 0.3) + ((1 - mean_saturation) * 0.2)
    haze_index = np.clip(haze_index, 0.0, 1.0)
    
    # Sky Tone Classification
    actual_hue = mean_hue * 180
    if mean_saturation < 0.08 and mean_value > 0.75:
        sky_tone = "grey-white"
    elif mean_saturation < 0.08:
        sky_tone = "grey"
    elif actual_hue < 15 or actual_hue > 165:
        sky_tone = "brown"
    elif actual_hue < 30:
        sky_tone = "brown-grey"
    elif actual_hue < 80 and mean_saturation > 0.2:
        sky_tone = "blue"
    elif actual_hue < 80:
        sky_tone = "grey-blue"
    else:
        sky_tone = "grey"
        
    # Color Cast Classification
    if mean_saturation < 0.1:
        color_cast = "none"
    elif actual_hue < 15 or actual_hue > 165:
        color_cast = "brown"
    elif 15 <= actual_hue < 30:
        color_cast = "orange"
    elif 30 <= actual_hue < 60:
        color_cast = "yellow"
    elif mean_value > 0.85 and mean_saturation < 0.15:
        color_cast = "white"
    else:
        color_cast = "none"
        
    return {
        "mean_r": round(float(mean_r), 4),
        "mean_g": round(float(mean_g), 4),
        "mean_b": round(float(mean_b), 4),
        "mean_hue": round(float(mean_hue), 4),
        "mean_saturation": round(float(mean_saturation), 4),
        "mean_value": round(float(mean_value), 4),
        "contrast_score": round(float(contrast_score), 4),
        "dark_channel_mean": round(float(dark_channel_mean), 4),
        "edge_density": round(float(edge_density), 4),
        "brightness_p10": round(float(brightness_p10), 4),
        "brightness_p50": round(float(brightness_p50), 4),
        "brightness_p90": round(float(brightness_p90), 4),
        "saturation_std": round(float(saturation_std), 4),
        "visibility_score": round(float(visibility_score), 4),
        "haze_index": round(float(haze_index), 4),
        "sky_tone": sky_tone,
        "color_cast": color_cast
    }
