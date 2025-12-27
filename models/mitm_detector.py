"""
MITM (Man-in-the-Middle) Attack Detection Model
Uses Random Forest for network traffic pattern analysis
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from typing import Dict, Tuple, Optional
import joblib
import os

from utils.data_generator import NetworkTrafficGenerator
from utils.preprocessor import TrafficDataPreprocessor


class MITMDetector:
    """
    MITM Detection using Random Forest Classifier
    Detects suspicious network traffic patterns indicative of MITM attacks
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize MITM detector
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
            class_weight='balanced'
        )
        self.preprocessor = TrafficDataPreprocessor()
        self.is_trained = False
        self.model_path = 'models/saved/mitm_detector.pkl'
        self.preprocessor_path = 'models/saved/mitm_preprocessor.pkl'
    
    def train(self, training_data: Optional[Dict[str, np.ndarray]] = None) -> 'MITMDetector':
        """
        Train the MITM detection model
        
        Args:
            training_data: Optional training data. If None, generates synthetic data
            
        Returns:
            Self for method chaining
        """
        if training_data is None:
            # Generate synthetic training data
            print("Generating synthetic training data...")
            generator = NetworkTrafficGenerator()
            training_data = generator.generate_mixed_traffic(n_normal=1000, n_attack=300)
        
        # Preprocess data
        print("Preprocessing data...")
        X = self.preprocessor.fit_transform(training_data)
        y = training_data['label']
        
        # Train model
        print(f"Training on {len(X)} samples...")
        self.model.fit(X, y)
        self.is_trained = True
        
        print("Training complete!")
        return self
    
    def predict(self, data: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict whether network traffic contains MITM attacks
        
        Args:
            data: Dictionary containing network traffic features
            
        Returns:
            Tuple of (predictions, probabilities)
            predictions: 1 for attack, 0 for normal
            probabilities: Probability of being an attack
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        # Preprocess data
        X = self.preprocessor.transform(data)
        
        # Predict
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)[:, 1]  # Probability of attack class
        
        return predictions, probabilities
    
    def predict_single(self, sample: Dict[str, float]) -> Tuple[bool, float, str]:
        """
        Predict a single network traffic sample
        
        Args:
            sample: Dictionary containing single network traffic measurement
            
        Returns:
            Tuple of (is_attack, confidence, threat_level)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        # Convert single sample to array format
        data = {key: np.array([value]) for key, value in sample.items()}
        
        # Predict
        predictions, probabilities = self.predict(data)
        
        is_attack = bool(predictions[0])
        confidence = float(probabilities[0]) * 100
        
        # Determine threat level based on confidence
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
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance scores
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance")
        
        feature_names = self.preprocessor.feature_names
        importances = self.model.feature_importances_
        
        return dict(zip(feature_names, importances))
    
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
        
        predictions, probabilities = self.predict(test_data)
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
def get_trained_mitm_detector() -> MITMDetector:
    """
    Get a trained MITM detector instance
    Loads from disk if available, otherwise trains a new model
    
    Returns:
        Trained MITMDetector instance
    """
    detector = MITMDetector()
    
    try:
        # Try to load existing model
        detector.load()
        print("Loaded existing MITM detector model")
    except FileNotFoundError:
        # Train new model if not found
        print("Training new MITM detector model...")
        detector.train()
        detector.save()
    
    return detector


if __name__ == "__main__":
    # Train and test the model
    print("=== MITM Detector Training ===")
    
    detector = MITMDetector()
    detector.train()
    
    # Evaluate on test data
    print("\n=== Evaluation ===")
    generator = NetworkTrafficGenerator()
    test_data = generator.generate_mixed_traffic(n_normal=200, n_attack=100)
    
    metrics = detector.evaluate(test_data)
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Precision: {metrics['precision']:.2%}")
    print(f"Recall: {metrics['recall']:.2%}")
    print(f"F1 Score: {metrics['f1_score']:.2%}")
    
    # Feature importance
    print("\n=== Feature Importance ===")
    importance = detector.get_feature_importance()
    for feature, score in sorted(importance.items(), key=lambda x: x[1], reverse=True):
        print(f"{feature}: {score:.4f}")
    
    # Save model
    detector.save()
    
    # Test single prediction
    print("\n=== Single Prediction Test ===")
    test_sample = {
        'packet_size': 900.0,
        'inter_arrival_time': 30.0,
        'packets_per_sec': 85.0,
        'protocol': 0.0,  # TCP
        'connection_duration': 70.0,
        'bytes_transferred': 76500.0,
        'rtt': 55.0
    }
    
    is_attack, confidence, threat_level = detector.predict_single(test_sample)
    print(f"Attack Detected: {is_attack}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"Threat Level: {threat_level}")
