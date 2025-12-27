"""
Multi-Model Trainer for FDIA and MITM Detection
Trains and compares 12+ ML algorithms for each attack type
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
import time
import json
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import os

# Anomaly Detection Models (for FDIA)
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM, SVC
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.covariance import EllipticEnvelope
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Classification Models (for MITM)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from lightgbm import LGBMClassifier

from utils.data_generator import SmartGridDataGenerator, NetworkTrafficGenerator
from utils.preprocessor import GridDataPreprocessor, TrafficDataPreprocessor


class MultiModelTrainer:
    """Train and compare multiple ML algorithms"""
    
    def __init__(self, task_type: str = 'fdia'):
        """
        Initialize multi-model trainer
        
        Args:
            task_type: 'fdia' or 'mitm'
        """
        self.task_type = task_type
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        
    def get_fdia_models(self) -> Dict[str, Any]:
        """Get all FDIA detection models"""
        return {
            'Isolation Forest': IsolationForest(contamination=0.1, random_state=42, n_jobs=-1),
            'Local Outlier Factor': LocalOutlierFactor(contamination=0.1, novelty=True, n_jobs=-1),
            'One-Class SVM': OneClassSVM(nu=0.1, kernel='rbf', gamma='auto'),
            'Elliptic Envelope': EllipticEnvelope(contamination=0.1, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            'XGBoost': XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1, eval_metric='logloss'),
            'SVM': SVC(kernel='rbf', probability=True, random_state=42),
            'KNN': KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
            'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'LightGBM': LGBMClassifier(n_estimators=100, random_state=42, verbose=-1, n_jobs=-1),
        }
    
    def get_mitm_models(self) -> Dict[str, Any]:
        """Get all MITM detection models"""
        return {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            'XGBoost': XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1, eval_metric='logloss'),
            'LightGBM': LGBMClassifier(n_estimators=100, random_state=42, verbose=-1, n_jobs=-1),
            'SVM': SVC(kernel='rbf', probability=True, random_state=42),
            'KNN': KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
            'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, n_jobs=-1),
            'Naive Bayes': GaussianNB(),
            'Neural Network': MLPClassifier(hidden_layer_sizes=(100, 50), random_state=42, max_iter=500),
            'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42),
            'Extra Trees': ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        }
    
    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray, 
                         X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Dict]:
        """
        Train all models and evaluate performance
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary of results for each model
        """
        # Get models based on task type
        if self.task_type == 'fdia':
            self.models = self.get_fdia_models()
        else:
            self.models = self.get_mitm_models()
        
        print(f"\n{'='*60}")
        print(f"Training {len(self.models)} models for {self.task_type.upper()} detection")
        print(f"{'='*60}\n")
        
        best_f1 = 0
        
        for name, model in self.models.items():
            print(f"Training {name}...")
            
            try:
                # Measure training time
                start_time = time.time()
                
                # Handle anomaly detection models differently
                if name in ['Isolation Forest', 'Local Outlier Factor', 'One-Class SVM', 'Elliptic Envelope']:
                    # Train only on normal data (label=0)
                    X_normal = X_train[y_train == 0]
                    model.fit(X_normal)
                    
                    # Predict (-1 for anomaly, 1 for normal)
                    y_pred_train = model.predict(X_train)
                    y_pred_test = model.predict(X_test)
                    
                    # Convert to binary (1 for attack, 0 for normal)
                    y_pred_train = (y_pred_train == -1).astype(int)
                    y_pred_test = (y_pred_test == -1).astype(int)
                    
                    # For probability scores (if available)
                    try:
                        y_prob_test = -model.score_samples(X_test)  # Negative score = anomaly
                        y_prob_test = (y_prob_test - y_prob_test.min()) / (y_prob_test.max() - y_prob_test.min())
                    except:
                        y_prob_test = y_pred_test.astype(float)
                else:
                    # Standard supervised learning
                    model.fit(X_train, y_train)
                    y_pred_train = model.predict(X_train)
                    y_pred_test = model.predict(X_test)
                    
                    # Get probability scores
                    try:
                        y_prob_test = model.predict_proba(X_test)[:, 1]
                    except:
                        y_prob_test = y_pred_test.astype(float)
                
                training_time = time.time() - start_time
                
                # Measure inference time
                start_time = time.time()
                _ = model.predict(X_test[:100])
                inference_time = (time.time() - start_time) / 100 * 1000  # ms per sample
                
                # Calculate metrics
                train_acc = accuracy_score(y_train, y_pred_train)
                test_acc = accuracy_score(y_test, y_pred_test)
                precision = precision_score(y_test, y_pred_test, zero_division=0)
                recall = recall_score(y_test, y_pred_test, zero_division=0)
                f1 = f1_score(y_test, y_pred_test, zero_division=0)
                
                try:
                    auc = roc_auc_score(y_test, y_prob_test)
                except:
                    auc = 0.0
                
                # Store results
                self.results[name] = {
                    'train_accuracy': train_acc,
                    'test_accuracy': test_acc,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'roc_auc': auc,
                    'training_time': training_time,
                    'inference_time_ms': inference_time,
                    'model': model
                }
                
                # Track best model
                if f1 > best_f1:
                    best_f1 = f1
                    self.best_model = model
                    self.best_model_name = name
                
                print(f"  ✓ Accuracy: {test_acc:.4f} | F1: {f1:.4f} | Time: {training_time:.2f}s")
                
            except Exception as e:
                print(f"  ✗ Failed: {str(e)}")
                self.results[name] = {
                    'error': str(e),
                    'train_accuracy': 0,
                    'test_accuracy': 0,
                    'precision': 0,
                    'recall': 0,
                    'f1_score': 0,
                    'roc_auc': 0,
                    'training_time': 0,
                    'inference_time_ms': 0
                }
        
        print(f"\n{'='*60}")
        print(f"Best Model: {self.best_model_name} (F1 Score: {best_f1:.4f})")
        print(f"{'='*60}\n")
        
        return self.results
    
    def get_comparison_dataframe(self) -> pd.DataFrame:
        """Get results as a pandas DataFrame"""
        data = []
        for name, metrics in self.results.items():
            if 'error' not in metrics:
                data.append({
                    'Model': name,
                    'Accuracy': metrics['test_accuracy'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1 Score': metrics['f1_score'],
                    'ROC-AUC': metrics['roc_auc'],
                    'Training Time (s)': metrics['training_time'],
                    'Inference Time (ms)': metrics['inference_time_ms']
                })
        
        df = pd.DataFrame(data)
        df = df.sort_values('F1 Score', ascending=False)
        return df
    
    def save_results(self, filepath: str = 'models/comparison_results.json'):
        """Save comparison results to JSON"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Prepare results for JSON (remove model objects)
        json_results = {}
        for name, metrics in self.results.items():
            json_results[name] = {k: v for k, v in metrics.items() if k != 'model'}
        
        with open(filepath, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        print(f"Results saved to {filepath}")
    
    def save_best_model(self, model_path: str = None):
        """Save the best performing model"""
        if self.best_model is None:
            print("No model trained yet!")
            return
        
        if model_path is None:
            model_path = f'models/saved/best_{self.task_type}_model.pkl'
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(self.best_model, model_path)
        
        # Save model name
        with open(f'models/saved/best_{self.task_type}_model_name.txt', 'w') as f:
            f.write(self.best_model_name)
        
        print(f"Best model ({self.best_model_name}) saved to {model_path}")


def train_fdia_models():
    """Train all FDIA detection models"""
    print("\n" + "="*60)
    print("FDIA DETECTION - MULTI-MODEL TRAINING")
    print("="*60)
    
    # Generate data
    generator = SmartGridDataGenerator()
    data = generator.generate_mixed_data(n_normal=2000, n_attack=500)
    
    # Preprocess
    preprocessor = GridDataPreprocessor()
    X = preprocessor.fit_transform(data)
    y = data['label']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train all models
    trainer = MultiModelTrainer(task_type='fdia')
    results = trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    # Display results
    df = trainer.get_comparison_dataframe()
    print("\n" + "="*60)
    print("FDIA DETECTION RESULTS")
    print("="*60)
    print(df.to_string(index=False))
    
    # Save results
    trainer.save_results(f'models/fdia_comparison_results.json')
    trainer.save_best_model()
    joblib.dump(preprocessor, 'models/saved/best_fdia_preprocessor.pkl')
    
    return trainer, df


def train_mitm_models():
    """Train all MITM detection models"""
    print("\n" + "="*60)
    print("MITM DETECTION - MULTI-MODEL TRAINING")
    print("="*60)
    
    # Generate data
    generator = NetworkTrafficGenerator()
    data = generator.generate_mixed_traffic(n_normal=2000, n_attack=500)
    
    # Preprocess
    preprocessor = TrafficDataPreprocessor()
    X = preprocessor.fit_transform(data)
    y = data['label']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train all models
    trainer = MultiModelTrainer(task_type='mitm')
    results = trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    # Display results
    df = trainer.get_comparison_dataframe()
    print("\n" + "="*60)
    print("MITM DETECTION RESULTS")
    print("="*60)
    print(df.to_string(index=False))
    
    # Save results
    trainer.save_results(f'models/mitm_comparison_results.json')
    trainer.save_best_model()
    joblib.dump(preprocessor, 'models/saved/best_mitm_preprocessor.pkl')
    
    return trainer, df


if __name__ == "__main__":
    # Train FDIA models
    fdia_trainer, fdia_df = train_fdia_models()
    
    print("\n" + "="*80 + "\n")
    
    # Train MITM models
    mitm_trainer, mitm_df = train_mitm_models()
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    print(f"\nBest FDIA Model: {fdia_trainer.best_model_name}")
    print(f"Best MITM Model: {mitm_trainer.best_model_name}")
    print("\nAll results saved to models/ directory")
