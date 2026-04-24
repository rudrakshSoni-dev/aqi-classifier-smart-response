import cv2
import numpy as np
from PIL import Image
import io
from fastapi import HTTPException

def validate_and_load_image(file_bytes: bytes, max_mb: float) -> tuple[np.ndarray, Image.Image]:
    """
    Validates image size and format, then loads it as both OpenCV and PIL formats.
    """
    if len(file_bytes) > max_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File too large. Maximum size is {max_mb}MB.")
    
    try:
        pil_image = Image.open(io.BytesIO(file_bytes))
        # Need to load the image into memory before returning it
        pil_image.load()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")
    
    # Convert PIL to CV2 BGR
    # Note: pil_image.convert("RGB") ensures we have 3 channels even for grayscale or RGBA
    rgb_img = np.array(pil_image.convert("RGB"))
    cv2_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    
    return cv2_img, pil_image

def resize_for_processing(cv2_img: np.ndarray, max_dim: int = 1024) -> np.ndarray:
    """
    Resizes image keeping aspect ratio if any dimension exceeds max_dim.
    """
    height, width = cv2_img.shape[:2]
    if max(height, width) <= max_dim:
        return cv2_img
    
    if width > height:
        new_width = max_dim
        new_height = int(height * (max_dim / width))
    else:
        new_height = max_dim
        new_width = int(width * (max_dim / height))
        
    return cv2.resize(cv2_img, (new_width, new_height), interpolation=cv2.INTER_AREA)
