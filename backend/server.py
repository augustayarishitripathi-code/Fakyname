from fastapi import FastAPI, APIRouter, HTTPException
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional
import uuid
from datetime import datetime, timezone

# Import ML model
from ml_model import load_model, predict, preprocess_text, train_model

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Load ML model at startup
model = None
vectorizer = None

@app.on_event("startup")
async def startup_event():
    global model, vectorizer
    logging.info("Loading ML model...")
    try:
        model, vectorizer, accuracy = load_model()
        if accuracy:
            logging.info(f"Model trained with accuracy: {accuracy:.2%}")
        else:
            logging.info("Model loaded from disk successfully")
    except Exception as e:
        logging.error(f"Error loading model: {e}")
        # Train a new model if loading fails
        model, vectorizer, accuracy = train_model()
        logging.info(f"New model trained with accuracy: {accuracy:.2%}")


# Define Models
class StatusCheck(BaseModel):
    model_config = ConfigDict(extra="ignore")
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    client_name: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class StatusCheckCreate(BaseModel):
    client_name: str

class NewsInput(BaseModel):
    text: str = Field(..., min_length=10, description="News text to analyze")

class PredictionResult(BaseModel):
    prediction: str
    confidence: float
    is_fake: bool
    processed_text: str
    word_count: int
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class PredictionHistory(BaseModel):
    id: str
    text_preview: str
    prediction: str
    confidence: float
    timestamp: str


# Routes
@api_router.get("/")
async def root():
    return {"message": "Fake News Detection API"}

@api_router.post("/predict", response_model=PredictionResult)
async def predict_news(input_data: NewsInput):
    """
    Analyze news text and predict if it's fake or real
    """
    global model, vectorizer
    
    if model is None or vectorizer is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    text = input_data.text.strip()
    
    if len(text) < 10:
        raise HTTPException(status_code=400, detail="Text must be at least 10 characters")
    
    # Get prediction
    result, confidence = predict(text, model, vectorizer)
    processed = preprocess_text(text)
    
    # Create response
    prediction_result = PredictionResult(
        prediction=result,
        confidence=confidence,
        is_fake=(result == "Fake"),
        processed_text=processed[:200] + "..." if len(processed) > 200 else processed,
        word_count=len(text.split())
    )
    
    # Save to database
    doc = prediction_result.model_dump()
    doc['original_text'] = text[:500]  # Store first 500 chars
    doc['timestamp'] = doc['timestamp'].isoformat()
    await db.predictions.insert_one(doc)
    
    return prediction_result

@api_router.get("/history", response_model=List[PredictionHistory])
async def get_prediction_history():
    """
    Get recent prediction history
    """
    predictions = await db.predictions.find(
        {}, 
        {"_id": 0, "id": 1, "original_text": 1, "prediction": 1, "confidence": 1, "timestamp": 1}
    ).sort("timestamp", -1).limit(10).to_list(10)
    
    result = []
    for pred in predictions:
        result.append(PredictionHistory(
            id=pred.get('id', ''),
            text_preview=pred.get('original_text', '')[:100] + "..." if len(pred.get('original_text', '')) > 100 else pred.get('original_text', ''),
            prediction=pred.get('prediction', ''),
            confidence=pred.get('confidence', 0),
            timestamp=pred.get('timestamp', '')
        ))
    
    return result

@api_router.get("/model-info")
async def get_model_info():
    """
    Get information about the loaded model
    """
    global model, vectorizer
    
    if model is None:
        return {"status": "not_loaded"}
    
    return {
        "status": "loaded",
        "model_type": "PassiveAggressiveClassifier",
        "vectorizer_type": "TF-IDF",
        "features": "Text preprocessing with stemming and stopword removal"
    }

@api_router.post("/status", response_model=StatusCheck)
async def create_status_check(input: StatusCheckCreate):
    status_dict = input.model_dump()
    status_obj = StatusCheck(**status_dict)
    
    doc = status_obj.model_dump()
    doc['timestamp'] = doc['timestamp'].isoformat()
    
    _ = await db.status_checks.insert_one(doc)
    return status_obj

@api_router.get("/status", response_model=List[StatusCheck])
async def get_status_checks():
    status_checks = await db.status_checks.find({}, {"_id": 0}).to_list(1000)
    
    for check in status_checks:
        if isinstance(check['timestamp'], str):
            check['timestamp'] = datetime.fromisoformat(check['timestamp'])
    
    return status_checks

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
