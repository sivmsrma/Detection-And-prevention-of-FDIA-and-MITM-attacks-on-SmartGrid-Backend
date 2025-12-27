# Smart Grid Security System - Backend

## 🛡️ FDIA & MITM Attack Detection Engine


This is the backend server for the Smart Grid Security System. It provides a FastAPI-based REST API and WebSocket interface for real-time monitoring and attack detection. It utilizes 22 different Machine Learning algorithms to detect False Data Injection Attacks (FDIA) and Man-in-the-Middle (MITM) attacks.

## ⚡ Quick Start

```bash
cd backend && python -m venv venv && source venv/bin/activate && pip install -r requirements.txt && uvicorn main:app --reload --host 0.0.0.0 --port 8000
```


## 🏗️ Architecture Flowchart

```mermaid
graph TD
    subgraph "Data Source"
        DG[Data Generator] -->|Normal/Attack Data| SIM[Simulation Engine]
        SIM -->|Real-time Stream| API
    end

    subgraph "Detection Engine"
        API[FastAPI Server] -->|Grid Data| FDIA[FDIA Detector]
        API -->|Network Data| MITM[MITM Detector]
        
        FDIA -->|Analysis| M1[XGBoost Model]
        MITM -->|Analysis| M2[Random Forest Model]
    end

    subgraph "Interface"
        API -->|JSON/WebSocket| FE[Frontend Dashboard]
        API -->|REST Response| CLI[External Clients]
    end

    style API fill:#3b82f6,stroke:#fff,color:#fff
    style FDIA fill:#ef4444,stroke:#fff,color:#fff
    style MITM fill:#f97316,stroke:#fff,color:#fff
    style M1 fill:#10b981,stroke:#fff,color:#fff
    style M2 fill:#10b981,stroke:#fff,color:#fff
```

## 🚀 Setup Instructions

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### 1. Create Virtual Environment
```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv venv

# Activate environment
# On Linux/Mac:
source venv/bin/activate
# On Windows:
# .\venv\Scripts\activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Server
```bash
# Make sure you are in the 'backend' directory and venv is activated
PYTHONPATH=. uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`.
Interactive API docs are at `http://localhost:8000/docs`.

## 📂 Project Structure

- `main.py`: Entry point for the FastAPI server
- `models/`: ML models and training scripts
  - `multi_model_trainer.py`: Script to train and compare all 22 algorithms
  - `fdia_detector.py`: FDIA detection logic
  - `mitm_detector.py`: MITM detection logic
- `utils/`: Helper utilities
  - `data_generator.py`: Synthetic data generation for smart grid and network traffic
  - `preprocessor.py`: Data preprocessing pipelines

## 🧠 Machine Learning Models

The system implements and compares 11 algorithms for each attack type:

| FDIA Algorithms | MITM Algorithms |
|-----------------|-----------------|
| **XGBoost** (Best) | **Random Forest** (Best) |
| LightGBM | XGBoost |
| Random Forest | SVG |
| Isolation Forest | Neural Network |
| ... and 7 others | ... and 7 others |

## 🔌 Key API Endpoints

- `GET /api/stats`: Get system statistics
- `POST /api/simulate/attack`: Toggle attack simulations
- `GET /api/models/comparison`: View model performance metrics
- `WS /ws/monitor`: Real-time WebSocket data stream
