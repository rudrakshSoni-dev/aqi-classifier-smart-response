The AQI Image Classification Service has been successfully implemented according to your requirements. All project
  files, dependencies, and business logic, including feature extraction, LLM analysis via Gemini 2.0 Flash, and
  rule-based reconciliation, are fully implemented and free of placeholders or incomplete code.

  **Service Overview**
   - *Core Logic*: Extracted atmospheric features (e.g., contrast, dark channel prior, edge density) are used for both
     rule-based classification and as context for Gemini 2.0 Flash analysis.
   - *Reliability*: The system reconciles LLM output against rule-based thresholds, automatically triggering an override if
     the LLM's confidence is "LOW" or its result deviates significantly from atmospheric scientific standards.
   - *Robustness*: The API includes input validation, error handling, and CORS support.

  **Running the Service**
   1. *Environment Setup*: Ensure you are in the aqi-classifier/ directory.
   2. *Configuration*: Copy .env.example to .env and provide your GEMINI_API_KEY.
   3. *Installation*: Install dependencies using:

   1    pip install -r requirements.txt
   4. *Startup*: Run the application with:

   1    python main.py
     The service will be accessible on http://0.0.0.0:8000.

  *Endpoints*
   - POST /classify: Upload an image file (field name: "image") to receive an AQIResult.
   - GET /health: Verify service status and model version.
   - GET /categories: Retrieve the AQI category definitions and health implications.
