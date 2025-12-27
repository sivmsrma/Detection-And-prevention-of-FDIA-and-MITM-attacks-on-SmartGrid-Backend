"""
FastAPI Backend Server for Smart Grid Attack Detection
Provides REST API and WebSocket endpoints for real-time monitoring
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional, Tuple
import asyncio
import json
from datetime import datetime

from models import get_trained_fdia_detector, get_trained_mitm_detector
from utils import (
    generate_realtime_grid_sample, 
    generate_realtime_traffic_sample,
    generate_realtime_fdia_attack_sample,
    generate_realtime_mitm_attack_sample
)

# Initialize FastAPI app
app = FastAPI(
    title="Smart Grid Attack Detection API",
    description="ML-powered detection of FDIA and MITM attacks on smart grids",
    version="1.0.0"
)

# CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize ML models
print("Initializing ML models...")
try:
    # Load best models
    import joblib
    fdia_detector_model = joblib.load('models/saved/best_fdia_model.pkl')
    fdia_preprocessor = joblib.load('models/saved/best_fdia_preprocessor.pkl')
    
    mitm_detector_model = joblib.load('models/saved/best_mitm_model.pkl')
    mitm_preprocessor = joblib.load('models/saved/best_mitm_preprocessor.pkl')
    
    # Load model names
    with open('models/saved/best_fdia_model_name.txt', 'r') as f:
        best_fdia_model_name = f.read().strip()
    with open('models/saved/best_mitm_model_name.txt', 'r') as f:
        best_mitm_model_name = f.read().strip()
    
    print(f"✓ Best FDIA Model: {best_fdia_model_name}")
    print(f"✓ Best MITM Model: {best_mitm_model_name}")
    
except FileNotFoundError:
    print("Warning: Best models not found, falling back to default models")
    from models import get_trained_fdia_detector, get_trained_mitm_detector
    fdia_detector = get_trained_fdia_detector()
    mitm_detector = get_trained_mitm_detector()
    fdia_detector_model = fdia_detector.model
    fdia_preprocessor = fdia_detector.preprocessor
    mitm_detector_model = mitm_detector.model
    mitm_preprocessor = mitm_detector.preprocessor
    best_fdia_model_name = "Isolation Forest"
    best_mitm_model_name = "Random Forest"

print("Models ready!")

# Store active WebSocket connections
active_connections: List[WebSocket] = []

# Statistics tracking
stats = {
    'total_requests': 0,
    'fdia_detections': 0,
    'mitm_detections': 0,
    'total_attacks_blocked': 0,
    'uptime_start': datetime.now().isoformat()
}


# Simulation State
simulation_state = {
    'fdia_active': False,
    'mitm_active': False
}


# Helper functions for predictions
import numpy as np

def predict_fdia_single(sample: Dict[str, float]) -> Tuple[bool, float, str]:
    """Predict FDIA attack for a single sample"""
    # Convert to array
    data = {key: np.array([value]) for key, value in sample.items()}
    X = fdia_preprocessor.transform(data)
    
    # Predict
    if best_fdia_model_name in ['Isolation Forest', 'Local Outlier Factor', 'One-Class SVM', 'Elliptic Envelope']:
        pred = fdia_detector_model.predict(X)
        is_attack = bool(pred[0] == -1)
        try:
            score = -fdia_detector_model.score_samples(X)[0]
            confidence = abs(score) * 100
        except:
            confidence = 50.0
    else:
        pred = fdia_detector_model.predict(X)
        is_attack = bool(pred[0])
        try:
            prob = fdia_detector_model.predict_proba(X)[0, 1]
            confidence = prob * 100
        except:
            confidence = 50.0
    
    # Determine threat level
    if is_attack:
        if confidence > 90:
            threat_level = "CRITICAL"
        elif confidence > 75:
            threat_level = "HIGH"
        elif confidence > 60:
            threat_level = "MEDIUM"
        else:
            threat_level = "LOW"
    else:
        threat_level = "NONE"
    
    return is_attack, confidence, threat_level


def predict_mitm_single(sample: Dict[str, float]) -> Tuple[bool, float, str]:
    """Predict MITM attack for a single sample"""
    # Convert to array
    data = {key: np.array([value]) for key, value in sample.items()}
    X = mitm_preprocessor.transform(data)
    
    # Predict
    pred = mitm_detector_model.predict(X)
    is_attack = bool(pred[0])
    
    try:
        prob = mitm_detector_model.predict_proba(X)[0, 1]
        confidence = prob * 100
    except:
        confidence = 50.0
    
    # Determine threat level
    if is_attack:
        if confidence > 90:
            threat_level = "CRITICAL"
        elif confidence > 75:
            threat_level = "HIGH"
        elif confidence > 60:
            threat_level = "MEDIUM"
        else:
            threat_level = "LOW"
    else:
        threat_level = "NONE"
    
    return is_attack, confidence, threat_level


# ===== Pydantic Models =====

class GridMeasurement(BaseModel):
    """Smart grid measurement data"""
    voltage: float
    current: float
    power: float
    frequency: float
    phase_angle: float


class NetworkTraffic(BaseModel):
    """Network traffic data"""
    packet_size: float
    inter_arrival_time: float
    packets_per_sec: float
    protocol: float
    connection_duration: float
    bytes_transferred: float
    rtt: float


class DetectionResponse(BaseModel):
    """Detection result response"""
    is_attack: bool
    confidence: float
    threat_level: str
    timestamp: str
    attack_type: str


class StatsResponse(BaseModel):
    """System statistics response"""
    total_requests: int
    fdia_detections: int
    mitm_detections: int
    total_attacks_blocked: int
    uptime_start: str
    current_time: str


class SimulationRequest(BaseModel):
    """Simulation control request"""
    type: str  # 'fdia' or 'mitm'
    active: bool


# ===== REST API Endpoints =====

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Smart Grid Attack Detection API",
        "version": "1.0.0",
        "status": "operational",
        "endpoints": {
            "fdia_detection": "/api/detect/fdia",
            "mitm_detection": "/api/detect/mitm",
            "statistics": "/api/stats",
            "websocket": "/ws/monitor"
        }
    }


@app.post("/api/detect/fdia", response_model=DetectionResponse)
async def detect_fdia(measurement: GridMeasurement):
    """
    Detect FDIA attacks in smart grid measurements
    
    Args:
        measurement: Grid measurement data
        
    Returns:
        Detection result with threat level
    """
    try:
        stats['total_requests'] += 1
        
        # Convert to dict for model
        sample = measurement.dict()
        
        # Detect attack
        is_attack, confidence, threat_level = predict_fdia_single(sample)
        
        if is_attack:
            stats['fdia_detections'] += 1
            stats['total_attacks_blocked'] += 1
        
        return DetectionResponse(
            is_attack=is_attack,
            confidence=confidence,
            threat_level=threat_level,
            timestamp=datetime.now().isoformat(),
            attack_type="FDIA"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/detect/mitm", response_model=DetectionResponse)
async def detect_mitm(traffic: NetworkTraffic):
    """
    Detect MITM attacks in network traffic
    
    Args:
        traffic: Network traffic data
        
    Returns:
        Detection result with threat level
    """
    try:
        stats['total_requests'] += 1
        
        # Convert to dict for model
        sample = traffic.dict()
        
        # Detect attack
        is_attack, confidence, threat_level = predict_mitm_single(sample)
        
        if is_attack:
            stats['mitm_detections'] += 1
            stats['total_attacks_blocked'] += 1
        
        return DetectionResponse(
            is_attack=is_attack,
            confidence=confidence,
            threat_level=threat_level,
            timestamp=datetime.now().isoformat(),
            attack_type="MITM"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats", response_model=StatsResponse)
async def get_stats():
    """
    Get system statistics
    
    Returns:
        Current system statistics
    """
    return StatsResponse(
        total_requests=stats['total_requests'],
        fdia_detections=stats['fdia_detections'],
        mitm_detections=stats['mitm_detections'],
        total_attacks_blocked=stats['total_attacks_blocked'],
        uptime_start=stats['uptime_start'],
        current_time=datetime.now().isoformat()
    )


@app.get("/api/generate/grid")
async def generate_grid_sample():
    """
    Generate a sample grid measurement for testing
    
    Returns:
        Sample grid measurement
    """
    return generate_realtime_grid_sample()


@app.get("/api/generate/traffic")
async def generate_traffic_sample():
    """
    Generate a sample network traffic for testing
    
    Returns:
        Sample network traffic
    """
    return generate_realtime_traffic_sample()


@app.get("/api/models/comparison")
async def get_model_comparison():
    """
    Get model comparison results
    
    Returns:
        Comparison of all trained models
    """
    try:
        import json
        import os
        
        results = {}
        
        # Load FDIA comparison
        if os.path.exists('models/fdia_comparison_results.json'):
            with open('models/fdia_comparison_results.json', 'r') as f:
                results['fdia'] = json.load(f)
        
        # Load MITM comparison
        if os.path.exists('models/mitm_comparison_results.json'):
            with open('models/mitm_comparison_results.json', 'r') as f:
                results['mitm'] = json.load(f)
        
        # Add best model info
        results['best_models'] = {
            'fdia': best_fdia_model_name,
            'mitm': best_mitm_model_name
        }
        
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/simulate/attack")
async def toggle_simulation(request: SimulationRequest):
    """
    Toggle attack simulation
    
    Args:
        request: Simulation control parameters
        
    Returns:
        Current simulation state
    """
    if request.type == 'fdia':
        simulation_state['fdia_active'] = request.active
    elif request.type == 'mitm':
        simulation_state['mitm_active'] = request.active
    else:
        raise HTTPException(status_code=400, detail="Invalid attack type. Use 'fdia' or 'mitm'")
        
    return {
        "message": f"{request.type.upper()} simulation {'started' if request.active else 'stopped'}",
        "state": simulation_state
    }


# ===== WebSocket Endpoint for Real-time Monitoring =====

@app.websocket("/ws/monitor")
async def websocket_monitor(websocket: WebSocket):
    """
    WebSocket endpoint for real-time monitoring
    Streams live grid data and attack detection results
    """
    await websocket.accept()
    active_connections.append(websocket)
    
    try:
        while True:
            # Generate real-time data (normal or attack based on simulation state)
            if simulation_state['fdia_active']:
                grid_sample = generate_realtime_fdia_attack_sample()
            else:
                grid_sample = generate_realtime_grid_sample()
                
            if simulation_state['mitm_active']:
                traffic_sample = generate_realtime_mitm_attack_sample()
            else:
                traffic_sample = generate_realtime_traffic_sample()
            
            # Detect attacks
            fdia_attack, fdia_conf, fdia_threat = predict_fdia_single(grid_sample)
            mitm_attack, mitm_conf, mitm_threat = predict_mitm_single(traffic_sample)
            
            # Update Statistics
            stats['total_requests'] += 2
            
            if fdia_attack:
                stats['fdia_detections'] += 1
                stats['total_attacks_blocked'] += 1
                
            if mitm_attack:
                stats['mitm_detections'] += 1
                stats['total_attacks_blocked'] += 1
            
            # Prepare response
            response = {
                'timestamp': datetime.now().isoformat(),
                'grid_data': grid_sample,
                'traffic_data': traffic_sample,
                'fdia_detection': {
                    'is_attack': fdia_attack,
                    'confidence': fdia_conf,
                    'threat_level': fdia_threat
                },
                'mitm_detection': {
                    'is_attack': mitm_attack,
                    'confidence': mitm_conf,
                    'threat_level': mitm_threat
                },
                'stats': {
                    'total_requests': stats['total_requests'],
                    'fdia_detections': stats['fdia_detections'],
                    'mitm_detections': stats['mitm_detections'],
                    'total_attacks_blocked': stats['total_attacks_blocked']
                }
            }
            
            # Send to client
            await websocket.send_json(response)
            
            # Wait before next update (1 second interval)
            await asyncio.sleep(1)
    
    except WebSocketDisconnect:
        active_connections.remove(websocket)
        print("Client disconnected from WebSocket")
    except Exception as e:
        print(f"WebSocket error: {e}")
        if websocket in active_connections:
            active_connections.remove(websocket)


@app.on_event("startup")
async def startup_event():
    """Run on application startup"""
    print("=" * 50)
    print("Smart Grid Attack Detection System")
    print("=" * 50)
    print("✓ FDIA Detector: Ready")
    print("✓ MITM Detector: Ready")
    print("✓ API Server: Running")
    print("=" * 50)


@app.on_event("shutdown")
async def shutdown_event():
    """Run on application shutdown"""
    print("Shutting down gracefully...")
    for connection in active_connections:
        await connection.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
