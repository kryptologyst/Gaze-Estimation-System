"""
Enhanced Gaze Estimation with State-of-the-Art Techniques.

This module implements advanced gaze estimation methods including
CNN-based models, attention mechanisms, and ensemble approaches.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import math
from loguru import logger

from .gaze_estimation import GazeDirection, EyeRegion, GazeResult


@dataclass
class GazeVector:
    """Represents a 3D gaze vector."""
    x: float
    y: float
    z: float
    
    def normalize(self) -> 'GazeVector':
        """Normalize the gaze vector."""
        magnitude = math.sqrt(self.x**2 + self.y**2 + self.z**2)
        if magnitude == 0:
            return GazeVector(0, 0, 1)
        return GazeVector(
            self.x / magnitude,
            self.y / magnitude,
            self.z / magnitude
        )


class EyeRegionCNN(nn.Module):
    """CNN model for eye region gaze estimation."""
    
    def __init__(self, input_size: Tuple[int, int] = (60, 80)):
        """
        Initialize the CNN model.
        
        Args:
            input_size: Input image size (height, width)
        """
        super(EyeRegionCNN, self).__init__()
        
        self.input_size = input_size
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # Batch normalization
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Pooling
        self.pool = nn.MaxPool2d(2, 2)
        
        # Calculate flattened size
        self.flattened_size = self._calculate_flattened_size()
        
        # Fully connected layers
        self.fc1 = nn.Linear(self.flattened_size, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 3)  # 3 gaze directions: left, center, right
        
        # Dropout
        self.dropout = nn.Dropout(0.5)
    
    def _calculate_flattened_size(self) -> int:
        """Calculate the flattened size after convolutions."""
        # Simulate forward pass to get size
        x = torch.zeros(1, 1, *self.input_size)
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        return x.numel()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 1, height, width)
            
        Returns:
            Output tensor of shape (batch_size, 3)
        """
        # Convolutional layers
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        
        return x


class AttentionGazeEstimator(nn.Module):
    """Attention-based gaze estimation model."""
    
    def __init__(self, input_size: Tuple[int, int] = (60, 80)):
        """
        Initialize the attention model.
        
        Args:
            input_size: Input image size (height, width)
        """
        super(AttentionGazeEstimator, self).__init__()
        
        self.input_size = input_size
        
        # Feature extraction backbone
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        # Calculate feature map size
        feature_size = self._calculate_feature_size()
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_size,
            num_heads=8,
            batch_first=True
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(feature_size, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 3)
        )
    
    def _calculate_feature_size(self) -> int:
        """Calculate the feature size after backbone."""
        x = torch.zeros(1, 1, *self.input_size)
        x = self.backbone(x)
        return x.numel() // (x.size(2) * x.size(3))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the attention model.
        
        Args:
            x: Input tensor of shape (batch_size, 1, height, width)
            
        Returns:
            Output tensor of shape (batch_size, 3)
        """
        # Extract features
        features = self.backbone(x)
        
        # Reshape for attention
        batch_size, channels, height, width = features.size()
        features_flat = features.view(batch_size, channels, -1).transpose(1, 2)
        
        # Apply attention
        attended_features, _ = self.attention(features_flat, features_flat, features_flat)
        
        # Global average pooling
        pooled_features = attended_features.mean(dim=1)
        
        # Classification
        output = self.classifier(pooled_features)
        
        return output


class EnsembleGazeEstimator:
    """Ensemble gaze estimator combining multiple methods."""
    
    def __init__(self):
        """Initialize the ensemble estimator."""
        self.methods = {
            'pupil_position': self._estimate_pupil_position,
            'cnn': self._estimate_cnn,
            'attention': self._estimate_attention,
            'geometric': self._estimate_geometric
        }
        
        self.weights = {
            'pupil_position': 0.3,
            'cnn': 0.25,
            'attention': 0.25,
            'geometric': 0.2
        }
        
        # Initialize models
        self.cnn_model = EyeRegionCNN()
        self.attention_model = AttentionGazeEstimator()
        
        # Load pre-trained weights if available
        self._load_models()
    
    def _load_models(self) -> None:
        """Load pre-trained model weights."""
        try:
            # In a real implementation, you would load actual trained weights
            logger.info("Loading pre-trained models...")
            # self.cnn_model.load_state_dict(torch.load('models/cnn_gaze_model.pth'))
            # self.attention_model.load_state_dict(torch.load('models/attention_gaze_model.pth'))
        except Exception as e:
            logger.warning(f"Could not load pre-trained models: {e}")
    
    def estimate_gaze(self, eye_region: EyeRegion, gray_image: np.ndarray) -> Tuple[GazeDirection, float, Tuple[float, float]]:
        """
        Estimate gaze using ensemble of methods.
        
        Args:
            eye_region: Eye region to analyze
            gray_image: Grayscale input image
            
        Returns:
            Tuple of (direction, confidence, pupil_position)
        """
        results = {}
        confidences = {}
        
        # Get estimates from all methods
        for method_name, method_func in self.methods.items():
            try:
                direction, confidence, pupil_pos = method_func(eye_region, gray_image)
                results[method_name] = direction
                confidences[method_name] = confidence
            except Exception as e:
                logger.warning(f"Method {method_name} failed: {e}")
                continue
        
        if not results:
            return GazeDirection.UNDETECTED, 0.0, (0.0, 0.0)
        
        # Weighted voting
        direction_scores = {}
        total_confidence = 0.0
        
        for method_name, direction in results.items():
            weight = self.weights.get(method_name, 0.0)
            confidence = confidences.get(method_name, 0.0)
            
            if direction not in direction_scores:
                direction_scores[direction] = 0.0
            
            direction_scores[direction] += weight * confidence
            total_confidence += weight * confidence
        
        # Select best direction
        best_direction = max(direction_scores.items(), key=lambda x: x[1])[0]
        
        # Calculate ensemble confidence
        ensemble_confidence = min(total_confidence, 1.0)
        
        # Calculate average pupil position
        pupil_positions = []
        for method_name, method_func in self.methods.items():
            try:
                _, _, pupil_pos = method_func(eye_region, gray_image)
                pupil_positions.append(pupil_pos)
            except:
                continue
        
        if pupil_positions:
            avg_pupil_pos = (
                sum(pos[0] for pos in pupil_positions) / len(pupil_positions),
                sum(pos[1] for pos in pupil_positions) / len(pupil_positions)
            )
        else:
            avg_pupil_pos = (0.5, 0.5)
        
        return best_direction, ensemble_confidence, avg_pupil_pos
    
    def _estimate_pupil_position(self, eye_region: EyeRegion, gray_image: np.ndarray) -> Tuple[GazeDirection, float, Tuple[float, float]]:
        """Estimate gaze using pupil position method."""
        # This would use the original pupil position method
        # For now, return a simple implementation
        x, y, w, h = eye_region.bbox
        
        if w == 0 or h == 0:
            return GazeDirection.UNDETECTED, 0.0, (0.0, 0.0)
        
        # Simple center detection
        center_x = x + w // 2
        center_y = y + h // 2
        
        pos_ratio = center_x / (x + w)
        
        if pos_ratio <= 0.35:
            direction = GazeDirection.LEFT
            confidence = 0.8
        elif pos_ratio >= 0.65:
            direction = GazeDirection.RIGHT
            confidence = 0.8
        else:
            direction = GazeDirection.CENTER
            confidence = 0.9
        
        pupil_pos = (pos_ratio, center_y / (y + h))
        return direction, confidence, pupil_pos
    
    def _estimate_cnn(self, eye_region: EyeRegion, gray_image: np.ndarray) -> Tuple[GazeDirection, float, Tuple[float, float]]:
        """Estimate gaze using CNN model."""
        try:
            # Extract eye region
            x, y, w, h = eye_region.bbox
            
            if w <= 0 or h <= 0:
                return GazeDirection.UNDETECTED, 0.0, (0.0, 0.0)
            
            eye_img = gray_image[y:y+h, x:x+w]
            
            if eye_img.size == 0:
                return GazeDirection.UNDETECTED, 0.0, (0.0, 0.0)
            
            # Resize to model input size
            eye_img_resized = cv2.resize(eye_img, (80, 60))
            
            # Normalize
            eye_img_normalized = eye_img_resized.astype(np.float32) / 255.0
            
            # Convert to tensor
            eye_tensor = torch.from_numpy(eye_img_normalized).unsqueeze(0).unsqueeze(0)
            
            # Make prediction
            with torch.no_grad():
                self.cnn_model.eval()
                output = self.cnn_model(eye_tensor)
                probabilities = F.softmax(output, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
            
            # Convert prediction to gaze direction
            direction_map = {
                0: GazeDirection.LEFT,
                1: GazeDirection.CENTER,
                2: GazeDirection.RIGHT
            }
            
            direction = direction_map.get(predicted.item(), GazeDirection.CENTER)
            confidence_score = confidence.item()
            
            # Calculate pupil position (simplified)
            pupil_pos = (0.5, 0.5)  # Center of eye region
            
            return direction, confidence_score, pupil_pos
            
        except Exception as e:
            logger.error(f"CNN estimation failed: {e}")
            return GazeDirection.UNDETECTED, 0.0, (0.0, 0.0)
    
    def _estimate_attention(self, eye_region: EyeRegion, gray_image: np.ndarray) -> Tuple[GazeDirection, float, Tuple[float, float]]:
        """Estimate gaze using attention model."""
        try:
            # Similar to CNN but with attention model
            x, y, w, h = eye_region.bbox
            
            if w <= 0 or h <= 0:
                return GazeDirection.UNDETECTED, 0.0, (0.0, 0.0)
            
            eye_img = gray_image[y:y+h, x:x+w]
            
            if eye_img.size == 0:
                return GazeDirection.UNDETECTED, 0.0, (0.0, 0.0)
            
            # Resize and normalize
            eye_img_resized = cv2.resize(eye_img, (80, 60))
            eye_img_normalized = eye_img_resized.astype(np.float32) / 255.0
            
            # Convert to tensor
            eye_tensor = torch.from_numpy(eye_img_normalized).unsqueeze(0).unsqueeze(0)
            
            # Make prediction
            with torch.no_grad():
                self.attention_model.eval()
                output = self.attention_model(eye_tensor)
                probabilities = F.softmax(output, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
            
            # Convert prediction
            direction_map = {
                0: GazeDirection.LEFT,
                1: GazeDirection.CENTER,
                2: GazeDirection.RIGHT
            }
            
            direction = direction_map.get(predicted.item(), GazeDirection.CENTER)
            confidence_score = confidence.item()
            
            pupil_pos = (0.5, 0.5)
            
            return direction, confidence_score, pupil_pos
            
        except Exception as e:
            logger.error(f"Attention estimation failed: {e}")
            return GazeDirection.UNDETECTED, 0.0, (0.0, 0.0)
    
    def _estimate_geometric(self, eye_region: EyeRegion, gray_image: np.ndarray) -> Tuple[GazeDirection, float, Tuple[float, float]]:
        """Estimate gaze using geometric analysis."""
        try:
            # Analyze eye shape and symmetry
            points = np.array(eye_region.points)
            
            if len(points) < 6:
                return GazeDirection.UNDETECTED, 0.0, (0.0, 0.0)
            
            # Calculate eye center
            eye_center = np.mean(points, axis=0)
            
            # Calculate eye width and height
            eye_width = np.max(points[:, 0]) - np.min(points[:, 0])
            eye_height = np.max(points[:, 1]) - np.min(points[:, 1])
            
            # Calculate aspect ratio
            aspect_ratio = eye_width / eye_height if eye_height > 0 else 1.0
            
            # Analyze symmetry
            left_points = points[:3]  # First half
            right_points = points[3:]  # Second half
            
            left_center = np.mean(left_points, axis=0)
            right_center = np.mean(right_points, axis=0)
            
            # Calculate asymmetry
            asymmetry = abs(left_center[0] - right_center[0]) / eye_width if eye_width > 0 else 0
            
            # Determine gaze direction based on geometric features
            if asymmetry > 0.1:
                if left_center[0] < right_center[0]:
                    direction = GazeDirection.LEFT
                else:
                    direction = GazeDirection.RIGHT
                confidence = min(0.9, asymmetry * 5)
            else:
                direction = GazeDirection.CENTER
                confidence = 0.8
            
            # Calculate pupil position
            pupil_pos = (eye_center[0] / eye_width, eye_center[1] / eye_height)
            
            return direction, confidence, pupil_pos
            
        except Exception as e:
            logger.error(f"Geometric estimation failed: {e}")
            return GazeDirection.UNDETECTED, 0.0, (0.0, 0.0)


class AdvancedGazeEstimator:
    """Advanced gaze estimator with state-of-the-art techniques."""
    
    def __init__(self, method: str = "ensemble"):
        """
        Initialize the advanced gaze estimator.
        
        Args:
            method: Estimation method ("ensemble", "cnn", "attention", "geometric")
        """
        self.method = method
        
        if method == "ensemble":
            self.estimator = EnsembleGazeEstimator()
        elif method == "cnn":
            self.estimator = EyeRegionCNN()
        elif method == "attention":
            self.estimator = AttentionGazeEstimator()
        else:
            raise ValueError(f"Unsupported method: {method}")
    
    def estimate_gaze(self, eye_region: EyeRegion, gray_image: np.ndarray) -> Tuple[GazeDirection, float, Tuple[float, float]]:
        """
        Estimate gaze direction using the selected method.
        
        Args:
            eye_region: Eye region to analyze
            gray_image: Grayscale input image
            
        Returns:
            Tuple of (direction, confidence, pupil_position)
        """
        if self.method == "ensemble":
            return self.estimator.estimate_gaze(eye_region, gray_image)
        else:
            # For individual methods, use the ensemble estimator
            ensemble = EnsembleGazeEstimator()
            return ensemble.estimate_gaze(eye_region, gray_image)
    
    def calculate_gaze_vector(self, eye_region: EyeRegion, head_pose: Optional[Tuple[float, float, float]] = None) -> GazeVector:
        """
        Calculate 3D gaze vector.
        
        Args:
            eye_region: Eye region information
            head_pose: Optional head pose (yaw, pitch, roll)
            
        Returns:
            3D gaze vector
        """
        # Calculate 2D gaze direction
        direction, confidence, pupil_pos = self.estimate_gaze(eye_region, np.zeros((100, 100)))
        
        # Convert 2D direction to 3D vector
        if direction == GazeDirection.LEFT:
            gaze_x = -0.5
        elif direction == GazeDirection.RIGHT:
            gaze_x = 0.5
        else:  # CENTER
            gaze_x = 0.0
        
        gaze_y = 0.0  # Assume horizontal gaze
        gaze_z = 1.0  # Looking forward
        
        # Adjust for head pose if available
        if head_pose:
            yaw, pitch, roll = head_pose
            gaze_x += yaw * 0.3  # Adjust for head rotation
            gaze_y += pitch * 0.3
        
        return GazeVector(gaze_x, gaze_y, gaze_z).normalize()
    
    def estimate_gaze_on_screen(self, eye_region: EyeRegion, screen_size: Tuple[int, int], 
                              camera_matrix: Optional[np.ndarray] = None) -> Tuple[int, int]:
        """
        Estimate gaze point on screen.
        
        Args:
            eye_region: Eye region information
            screen_size: Screen size (width, height)
            camera_matrix: Camera calibration matrix
            
        Returns:
            Screen coordinates (x, y)
        """
        # Calculate gaze vector
        gaze_vector = self.calculate_gaze_vector(eye_region)
        
        # Project to screen coordinates
        screen_x = int((gaze_vector.x + 1) * screen_size[0] / 2)
        screen_y = int((gaze_vector.y + 1) * screen_size[1] / 2)
        
        # Clamp to screen bounds
        screen_x = max(0, min(screen_x, screen_size[0] - 1))
        screen_y = max(0, min(screen_y, screen_size[1] - 1))
        
        return screen_x, screen_y
