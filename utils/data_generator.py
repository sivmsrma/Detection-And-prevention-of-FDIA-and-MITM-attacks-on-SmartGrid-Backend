"""
Data Generator for Smart Grid Simulation
Generates synthetic smart grid data for normal operations and attack scenarios
"""

import numpy as np
from typing import Dict, List, Tuple
from datetime import datetime


class SmartGridDataGenerator:
    """Generate synthetic smart grid measurement data"""
    
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
        self.base_voltage = 230.0  # Base voltage in volts
        self.base_current = 10.0   # Base current in amperes
        
    def generate_normal_data(self, n_samples: int = 100) -> Dict[str, np.ndarray]:
        """
        Generate normal smart grid operational data
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            Dictionary containing voltage, current, power, frequency measurements
        """
        # Normal voltage with small variations (±5%)
        voltage = np.random.normal(self.base_voltage, self.base_voltage * 0.02, n_samples)
        
        # Normal current with variations
        current = np.random.normal(self.base_current, self.base_current * 0.03, n_samples)
        
        # Power = Voltage × Current (with power factor)
        power_factor = np.random.uniform(0.95, 1.0, n_samples)
        power = voltage * current * power_factor
        
        # Frequency (50 Hz with minimal variation)
        frequency = np.random.normal(50.0, 0.05, n_samples)
        
        # Phase angle
        phase_angle = np.random.normal(0, 2, n_samples)
        
        # Timestamps
        timestamps = [datetime.now().timestamp() + i for i in range(n_samples)]
        
        return {
            'voltage': voltage,
            'current': current,
            'power': power,
            'frequency': frequency,
            'phase_angle': phase_angle,
            'timestamps': np.array(timestamps),
            'label': np.zeros(n_samples)  # 0 = normal
        }
    
    def generate_fdia_attack_data(self, n_samples: int = 100) -> Dict[str, np.ndarray]:
        """
        Generate FDIA attack data with injected false measurements
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            Dictionary containing manipulated measurements
        """
        # Start with normal data
        data = self.generate_normal_data(n_samples)
        
        # Inject false data into random samples (30-50% of data)
        attack_indices = np.random.choice(n_samples, size=int(n_samples * 0.4), replace=False)
        
        # Manipulate voltage readings (±15-30% deviation)
        data['voltage'][attack_indices] *= np.random.uniform(0.7, 1.3, len(attack_indices))
        
        # Manipulate current readings
        data['current'][attack_indices] *= np.random.uniform(0.6, 1.4, len(attack_indices))
        
        # Recalculate power with manipulated values
        data['power'][attack_indices] = (
            data['voltage'][attack_indices] * 
            data['current'][attack_indices] * 
            np.random.uniform(0.95, 1.0, len(attack_indices))
        )
        
        # Mark as attack
        data['label'] = np.ones(n_samples)  # 1 = FDIA attack
        
        return data
    
    def generate_mixed_data(self, n_normal: int = 500, n_attack: int = 100) -> Dict[str, np.ndarray]:
        """
        Generate mixed dataset with both normal and attack samples
        
        Args:
            n_normal: Number of normal samples
            n_attack: Number of attack samples
            
        Returns:
            Combined dataset
        """
        normal_data = self.generate_normal_data(n_normal)
        attack_data = self.generate_fdia_attack_data(n_attack)
        
        # Combine datasets
        combined = {}
        for key in normal_data.keys():
            combined[key] = np.concatenate([normal_data[key], attack_data[key]])
        
        # Shuffle the data
        indices = np.random.permutation(len(combined['label']))
        for key in combined.keys():
            combined[key] = combined[key][indices]
        
        return combined


class NetworkTrafficGenerator:
    """Generate synthetic network traffic data for MITM detection"""
    
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
    
    def generate_normal_traffic(self, n_samples: int = 100) -> Dict[str, np.ndarray]:
        """
        Generate normal network traffic patterns
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            Dictionary containing network traffic features
        """
        # Packet size (bytes) - normal distribution
        packet_size = np.random.normal(512, 100, n_samples).clip(64, 1500)
        
        # Inter-arrival time (ms) - exponential distribution
        inter_arrival_time = np.random.exponential(10, n_samples)
        
        # Number of packets per second
        packets_per_sec = np.random.poisson(50, n_samples)
        
        # Protocol distribution (0=TCP, 1=UDP)
        protocol = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
        
        # Connection duration (seconds)
        connection_duration = np.random.exponential(30, n_samples)
        
        # Bytes transferred
        bytes_transferred = packet_size * packets_per_sec
        
        # RTT (Round Trip Time) in ms
        rtt = np.random.normal(20, 5, n_samples).clip(1, 100)
        
        return {
            'packet_size': packet_size,
            'inter_arrival_time': inter_arrival_time,
            'packets_per_sec': packets_per_sec,
            'protocol': protocol,
            'connection_duration': connection_duration,
            'bytes_transferred': bytes_transferred,
            'rtt': rtt,
            'label': np.zeros(n_samples)  # 0 = normal
        }
    
    def generate_mitm_attack_traffic(self, n_samples: int = 100) -> Dict[str, np.ndarray]:
        """
        Generate MITM attack traffic patterns
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            Dictionary containing suspicious network traffic features
        """
        # MITM attacks show different patterns
        
        # Larger packet sizes due to data interception
        packet_size = np.random.normal(800, 150, n_samples).clip(64, 1500)
        
        # Irregular inter-arrival times
        inter_arrival_time = np.random.exponential(25, n_samples)
        
        # Higher packet rate
        packets_per_sec = np.random.poisson(80, n_samples)
        
        # More TCP traffic (interception)
        protocol = np.random.choice([0, 1], n_samples, p=[0.9, 0.1])
        
        # Longer connection durations (persistent connection)
        connection_duration = np.random.exponential(60, n_samples)
        
        # Higher bytes transferred
        bytes_transferred = packet_size * packets_per_sec * 1.5
        
        # Increased RTT due to man-in-the-middle relay
        rtt = np.random.normal(45, 15, n_samples).clip(20, 200)
        
        return {
            'packet_size': packet_size,
            'inter_arrival_time': inter_arrival_time,
            'packets_per_sec': packets_per_sec,
            'protocol': protocol,
            'connection_duration': connection_duration,
            'bytes_transferred': bytes_transferred,
            'rtt': rtt,
            'label': np.ones(n_samples)  # 1 = MITM attack
        }
    
    def generate_mixed_traffic(self, n_normal: int = 500, n_attack: int = 100) -> Dict[str, np.ndarray]:
        """
        Generate mixed network traffic dataset
        
        Args:
            n_normal: Number of normal samples
            n_attack: Number of attack samples
            
        Returns:
            Combined dataset
        """
        normal_data = self.generate_normal_traffic(n_normal)
        attack_data = self.generate_mitm_attack_traffic(n_attack)
        
        # Combine datasets
        combined = {}
        for key in normal_data.keys():
            combined[key] = np.concatenate([normal_data[key], attack_data[key]])
        
        # Shuffle the data
        indices = np.random.permutation(len(combined['label']))
        for key in combined.keys():
            combined[key] = combined[key][indices]
        
        return combined


# Utility functions for real-time data generation
def generate_realtime_grid_sample() -> Dict[str, float]:
    """Generate a single real-time smart grid measurement"""
    generator = SmartGridDataGenerator()
    data = generator.generate_normal_data(1)
    
    return {
        'voltage': float(data['voltage'][0]),
        'current': float(data['current'][0]),
        'power': float(data['power'][0]),
        'frequency': float(data['frequency'][0]),
        'phase_angle': float(data['phase_angle'][0]),
        'timestamp': float(data['timestamps'][0])
    }


def generate_realtime_traffic_sample() -> Dict[str, float]:
    """Generate a single real-time network traffic measurement"""
    generator = NetworkTrafficGenerator()
    data = generator.generate_normal_traffic(1)
    
    return {
        'packet_size': float(data['packet_size'][0]),
        'inter_arrival_time': float(data['inter_arrival_time'][0]),
        'packets_per_sec': float(data['packets_per_sec'][0]),
        'protocol': float(data['protocol'][0]),
        'connection_duration': float(data['connection_duration'][0]),
        'bytes_transferred': float(data['bytes_transferred'][0]),
        'rtt': float(data['rtt'][0])
    }


def generate_realtime_fdia_attack_sample() -> Dict[str, float]:
    """Generate a single real-time FDIA attack measurement"""
    generator = SmartGridDataGenerator()
    data = generator.generate_fdia_attack_data(1)
    
    return {
        'voltage': float(data['voltage'][0]),
        'current': float(data['current'][0]),
        'power': float(data['power'][0]),
        'frequency': float(data['frequency'][0]),
        'phase_angle': float(data['phase_angle'][0]),
        'timestamp': datetime.now().timestamp()
    }


def generate_realtime_mitm_attack_sample() -> Dict[str, float]:
    """Generate a single real-time MITM attack measurement"""
    generator = NetworkTrafficGenerator()
    data = generator.generate_mitm_attack_traffic(1)
    
    return {
        'packet_size': float(data['packet_size'][0]),
        'inter_arrival_time': float(data['inter_arrival_time'][0]),
        'packets_per_sec': float(data['packets_per_sec'][0]),
        'protocol': float(data['protocol'][0]),
        'connection_duration': float(data['connection_duration'][0]),
        'bytes_transferred': float(data['bytes_transferred'][0]),
        'rtt': float(data['rtt'][0])
    }
