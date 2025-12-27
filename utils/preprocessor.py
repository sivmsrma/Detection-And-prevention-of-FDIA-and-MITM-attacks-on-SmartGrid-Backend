"""
Data Preprocessing Utilities
Feature extraction and normalization for ML models
"""

import numpy as np
from typing import Dict, List, Tuple
from sklearn.preprocessing import StandardScaler, MinMaxScaler


class GridDataPreprocessor:
    """Preprocess smart grid measurement data for FDIA detection"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = [
            'voltage', 'current', 'power', 
            'frequency', 'phase_angle'
        ]
        self.fitted = False
    
    def fit(self, data: Dict[str, np.ndarray]) -> 'GridDataPreprocessor':
        """
        Fit the scaler on training data
        
        Args:
            data: Dictionary containing grid measurements
            
        Returns:
            Self for method chaining
        """
        features = self._extract_features(data)
        self.scaler.fit(features)
        self.fitted = True
        return self
    
    def transform(self, data: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Transform data using fitted scaler
        
        Args:
            data: Dictionary containing grid measurements
            
        Returns:
            Normalized feature matrix
        """
        if not self.fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        features = self._extract_features(data)
        return self.scaler.transform(features)
    
    def fit_transform(self, data: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Fit and transform in one step
        
        Args:
            data: Dictionary containing grid measurements
            
        Returns:
            Normalized feature matrix
        """
        features = self._extract_features(data)
        self.fitted = True
        return self.scaler.fit_transform(features)
    
    def _extract_features(self, data: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Extract feature matrix from data dictionary
        
        Args:
            data: Dictionary containing grid measurements
            
        Returns:
            Feature matrix (n_samples, n_features)
        """
        features = []
        for feature_name in self.feature_names:
            if feature_name in data:
                features.append(data[feature_name])
        
        return np.column_stack(features)
    
    def add_derived_features(self, data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Add derived features for better detection
        
        Args:
            data: Dictionary containing grid measurements
            
        Returns:
            Enhanced data dictionary with derived features
        """
        enhanced_data = data.copy()
        
        # Power factor (if not already present)
        if 'power_factor' not in enhanced_data:
            enhanced_data['power_factor'] = (
                enhanced_data['power'] / 
                (enhanced_data['voltage'] * enhanced_data['current'] + 1e-6)
            )
        
        # Voltage deviation from nominal
        enhanced_data['voltage_deviation'] = np.abs(
            enhanced_data['voltage'] - 230.0
        ) / 230.0
        
        # Current deviation from nominal
        enhanced_data['current_deviation'] = np.abs(
            enhanced_data['current'] - 10.0
        ) / 10.0
        
        # Frequency deviation from 50 Hz
        enhanced_data['frequency_deviation'] = np.abs(
            enhanced_data['frequency'] - 50.0
        )
        
        return enhanced_data


class TrafficDataPreprocessor:
    """Preprocess network traffic data for MITM detection"""
    
    def __init__(self):
        self.scaler = MinMaxScaler()
        self.feature_names = [
            'packet_size', 'inter_arrival_time', 'packets_per_sec',
            'protocol', 'connection_duration', 'bytes_transferred', 'rtt'
        ]
        self.fitted = False
    
    def fit(self, data: Dict[str, np.ndarray]) -> 'TrafficDataPreprocessor':
        """
        Fit the scaler on training data
        
        Args:
            data: Dictionary containing network traffic features
            
        Returns:
            Self for method chaining
        """
        features = self._extract_features(data)
        self.scaler.fit(features)
        self.fitted = True
        return self
    
    def transform(self, data: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Transform data using fitted scaler
        
        Args:
            data: Dictionary containing network traffic features
            
        Returns:
            Normalized feature matrix
        """
        if not self.fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        features = self._extract_features(data)
        return self.scaler.transform(features)
    
    def fit_transform(self, data: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Fit and transform in one step
        
        Args:
            data: Dictionary containing network traffic features
            
        Returns:
            Normalized feature matrix
        """
        features = self._extract_features(data)
        self.fitted = True
        return self.scaler.fit_transform(features)
    
    def _extract_features(self, data: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Extract feature matrix from data dictionary
        
        Args:
            data: Dictionary containing network traffic features
            
        Returns:
            Feature matrix (n_samples, n_features)
        """
        features = []
        for feature_name in self.feature_names:
            if feature_name in data:
                features.append(data[feature_name])
        
        return np.column_stack(features)
    
    def add_derived_features(self, data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Add derived features for better MITM detection
        
        Args:
            data: Dictionary containing network traffic features
            
        Returns:
            Enhanced data dictionary with derived features
        """
        enhanced_data = data.copy()
        
        # Throughput (bytes per second)
        enhanced_data['throughput'] = (
            enhanced_data['bytes_transferred'] / 
            (enhanced_data['connection_duration'] + 1e-6)
        )
        
        # Packet rate variability
        enhanced_data['packet_rate_std'] = np.std(
            enhanced_data['packets_per_sec']
        ) * np.ones_like(enhanced_data['packets_per_sec'])
        
        # RTT anomaly score (deviation from median)
        median_rtt = np.median(enhanced_data['rtt'])
        enhanced_data['rtt_anomaly'] = np.abs(
            enhanced_data['rtt'] - median_rtt
        ) / (median_rtt + 1e-6)
        
        return enhanced_data


def prepare_single_sample(sample: Dict[str, float], feature_names: List[str]) -> np.ndarray:
    """
    Prepare a single sample for prediction
    
    Args:
        sample: Dictionary containing feature values
        feature_names: List of feature names in order
        
    Returns:
        Feature array ready for prediction
    """
    features = [sample.get(name, 0.0) for name in feature_names]
    return np.array(features).reshape(1, -1)
