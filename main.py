import logging
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from config import settings
from utils.image_utils import validate_and_load_image, resize_for_processing
from services.feature_extractor import extract_features
from services.encoder import encode_features
from services.llm_analyzer import analyze_with_llm
from services.classifier import final_classify, AQI_METADATA
from models.schemas import AQIResult, ImageFeatures

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AQI Classifier API",
    description="Classifies air quality from images using feature extraction + Gemini 2.0 Flash",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    """
    Verifies configuration and prints startup information.
    """
    if not settings.GEMINI_API_KEY or settings.GEMINI_API_KEY == "your_gemini_api_key_here":
        raise RuntimeError("GEMINI_API_KEY is not set in environment or .env file")
    print(f"AQI Classifier running on http://{settings.HOST}:{settings.PORT}")

@app.post("/classify", response_model=AQIResult)
async def classify_image(image: UploadFile = File(...)):
    """
    Endpoint to classify air quality from an uploaded image.
    
    Processes the image through:
    1. Validation and loading
    2. Resizing for optimal processing
    3. Quantitative feature extraction
    4. Qualitative LLM analysis
    5. Rule-based reconciliation
    """
    try:
        # Read file bytes
        file_bytes = await image.read()
        
        # Validate and load image (OpenCV BGR and PIL)
        cv2_img, _ = validate_and_load_image(file_bytes, settings.MAX_IMAGE_SIZE_MB)
        
        # Resize if necessary
        cv2_img = resize_for_processing(cv2_img)
        
        # Extract features (Quantitative)
        features_dict = extract_features(cv2_img)
        
        # Validate schema
        ImageFeatures(**features_dict)
        
        # Encode for LLM (Qualitative)
        encoded_str = encode_features(features_dict)
        
        # Analyze with LLM
        llm_result = analyze_with_llm(encoded_str)
        
        # Final classification (Rule reconciliation)
        aqi_result = final_classify(llm_result, features_dict, settings.CONFIDENCE_THRESHOLD)
        
        return aqi_result
        
    except HTTPException as e:
        # Re-raise HTTP exceptions as-is
        raise e
    except Exception as e:
        # Wrap any other exceptions as 500 Internal Server Error
        logger.error(f"Unexpected error during classification: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

@app.get("/health")
async def health_check():
    """
    Simple health check endpoint.
    """
    return {"status": "ok", "model": "gemini-3.1-flash-lite-preview"}

@app.get("/categories")
async def get_categories():
    """
    Returns a list of all AQI categories and their descriptions.
    """
    categories = []
    for cat_name, data in AQI_METADATA.items():
        categories.append({
            "category": cat_name,
            "aqi_range": data["aqi_range"],
            "health_implication": data["health_implication"]
        })
    return categories

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=True)
