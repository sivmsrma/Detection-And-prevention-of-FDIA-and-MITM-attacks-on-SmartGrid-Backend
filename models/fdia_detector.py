"""
FDIA (False Data Injection Attack) Detection Model
Uses Isolation Forest for anomaly detection in smart grid measurements
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from typing import Dict, Tuple, Optional
import joblib
import os

from utils.data_generator import SmartGridDataGenerator
from utils.preprocessor import GridDataPreprocessor


class FDIADetector:
    """
    FDIA Detection using Isolation Forest
    Detects anomalies in smart grid voltage, current, and power measurements
    """
    
    def __init__(self, contamination: float = 0.1, random_state: int = 42):
        """
        Initialize FDIA detector
        
        Args:
            contamination: Expected proportion of outliers (0.0 to 0.5)
            random_state: Random seed for reproducibility
        """
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100,
            max_samples='auto',
            bootstrap=False,
            n_jobs=-1
        )
        self.preprocessor = GridDataPreprocessor()
        self.is_trained = False
        self.model_path = 'models/saved/fdia_detector.pkl'
        self.preprocessor_path = 'models/saved/fdia_preprocessor.pkl'
    
    def train(self, training_data: Optional[Dict[str, np.ndarray]] = None) -> 'FDIADetector':
        """
        Train the FDIA detection model
        
        Args:
            training_data: Optional training data. If None, generates synthetic data
            
        Returns:
            Self for method chaining
        """
        if training_data is None:
            # Generate synthetic training data
            print("Generating synthetic training data...")
            generator = SmartGridDataGenerator()
            training_data = generator.generate_mixed_data(n_normal=1000, n_attack=200)
        
        # Preprocess data
        print("Preprocessing data...")
        X = self.preprocessor.fit_transform(training_data)
        
        # Train model on normal data only (unsupervised)
        # Filter to get only normal samples for training
        normal_indices = training_data['label'] == 0
        X_normal = X[normal_indices]
        
        print(f"Training on {len(X_normal)} normal samples...")
        self.model.fit(X_normal)
        self.is_trained = True
        
        print("Training complete!")
        return self
    
    def predict(self, data: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict whether samples contain FDIA attacks
        
        Args:
            data: Dictionary containing grid measurements
            
        Returns:
            Tuple of (predictions, anomaly_scores)
            predictions: 1 for attack, 0 for normal
            anomaly_scores: Anomaly scores (lower = more anomalous)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        # Preprocess data
        X = self.preprocessor.transform(data)
        
        # Predict (-1 for anomaly, 1 for normal)
        predictions = self.model.predict(X)
        
        # Get anomaly scores
        anomaly_scores = self.model.score_samples(X)
        
        # Convert to binary (1 for attack, 0 for normal)
        binary_predictions = (predictions == -1).astype(int)
        
        return binary_predictions, anomaly_scores
    
    def predict_single(self, sample: Dict[str, float]) -> Tuple[bool, float, str]:
        """
        Predict a single sample
        
        Args:
            sample: Dictionary containing single grid measurement
            
        Returns:
            Tuple of (is_attack, confidence, threat_level)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        # Convert single sample to array format
        data = {key: np.array([value]) for key, value in sample.items()}
        
        # Predict
        predictions, scores = self.predict(data)
        
        is_attack = bool(predictions[0])
        anomaly_score = float(scores[0])
        
        # Calculate confidence (normalized score)
        # Isolation Forest scores are typically between -0.5 and 0.5
        confidence = abs(anomaly_score) * 100
        
        # Determine threat level
        if is_attack:
            if anomaly_score < -0.3:
                threat_level = "CRITICAL"
            elif anomaly_score < -0.2:
                threat_level = "HIGH"
            else:
                threat_level = "MEDIUM"
        else:
            threat_level = "NONE"
        
        return is_attack, confidence, threat_level
    
    def evaluate(self, test_data: Dict[str, np.ndarray]) -> Dict[str, float]:
        """
        Evaluate model performance
        
        Args:
            test_data: Dictionary containing test data with labels
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        predictions, scores = self.predict(test_data)
        true_labels = test_data['label']
        
        # Calculate metrics
        tp = np.sum((predictions == 1) & (true_labels == 1))
        tn = np.sum((predictions == 0) & (true_labels == 0))
        fp = np.sum((predictions == 1) & (true_labels == 0))
        fn = np.sum((predictions == 0) & (true_labels == 1))
        
        accuracy = (tp + tn) / len(true_labels)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'true_positives': int(tp),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn)
        }
    
    def save(self, model_path: Optional[str] = None, preprocessor_path: Optional[str] = None):
        """
        Save trained model and preprocessor to disk
        
        Args:
            model_path: Path to save model
            preprocessor_path: Path to save preprocessor
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_path = model_path or self.model_path
        preprocessor_path = preprocessor_path or self.preprocessor_path
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        joblib.dump(self.model, model_path)
        joblib.dump(self.preprocessor, preprocessor_path)
        print(f"Model saved to {model_path}")
        print(f"Preprocessor saved to {preprocessor_path}")
    
    def load(self, model_path: Optional[str] = None, preprocessor_path: Optional[str] = None):
        """
        Load trained model and preprocessor from disk
        
        Args:
            model_path: Path to load model from
            preprocessor_path: Path to load preprocessor from
        """
        model_path = model_path or self.model_path
        preprocessor_path = preprocessor_path or self.preprocessor_path
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not os.path.exists(preprocessor_path):
            raise FileNotFoundError(f"Preprocessor file not found: {preprocessor_path}")
        
        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)
        self.is_trained = True
        print(f"Model loaded from {model_path}")
        print(f"Preprocessor loaded from {preprocessor_path}")


# Initialize and train model on import (for quick startup)
def get_trained_fdia_detector() -> FDIADetector:
    """
    Get a trained FDIA detector instance
    Loads from disk if available, otherwise trains a new model
    
    Returns:
        Trained FDIADetector instance
    """
    detector = FDIADetector()
    
    try:
        # Try to load existing model
        detector.load()
        print("Loaded existing FDIA detector model")
    except FileNotFoundError:
        # Train new model if not found
        print("Training new FDIA detector model...")
        detector.train()
        detector.save()
    
    return detector


if __name__ == "__main__":
    # Train and test the model
    print("=== FDIA Detector Training ===")
    
    detector = FDIADetector()
    detector.train()
    
    # Evaluate on test data
    print("\n=== Evaluation ===")
    generator = SmartGridDataGenerator()
    test_data = generator.generate_mixed_data(n_normal=200, n_attack=50)
    
    metrics = detector.evaluate(test_data)
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Precision: {metrics['precision']:.2%}")
    print(f"Recall: {metrics['recall']:.2%}")
    print(f"F1 Score: {metrics['f1_score']:.2%}")
    
    # Save model
    detector.save()
    
    # Test single prediction
    print("\n=== Single Prediction Test ===")
    test_sample = {
        'voltage': 250.0,  # Abnormal voltage
        'current': 15.0,   # Abnormal current
        'power': 3750.0,
        'frequency': 50.0,
        'phase_angle': 0.0
    }
    
    is_attack, confidence, threat_level = detector.predict_single(test_sample)
    print(f"Attack Detected: {is_attack}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"Threat Level: {threat_level}")
