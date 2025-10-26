"""
Configuration management module for the Gaze Estimation System.

This module handles loading and managing configuration settings from YAML files
and environment variables.
"""

import os
import yaml
from typing import Dict, Any, Optional
from pathlib import Path
from loguru import logger


class Config:
    """Configuration manager for the Gaze Estimation System."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the configuration manager.
        
        Args:
            config_path: Path to the configuration file. If None, uses default path.
        """
        self.config_path = config_path or "config/config.yaml"
        self._config: Dict[str, Any] = {}
        self._load_config()
    
    def _load_config(self) -> None:
        """Load configuration from YAML file."""
        try:
            config_file = Path(self.config_path)
            if config_file.exists():
                with open(config_file, 'r') as file:
                    self._config = yaml.safe_load(file) or {}
                logger.info(f"Configuration loaded from {self.config_path}")
            else:
                logger.warning(f"Configuration file not found: {self.config_path}")
                self._config = self._get_default_config()
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            self._config = self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration settings."""
        return {
            "model": {
                "face_detector": "dlib",
                "landmark_predictor_path": "models/shape_predictor_68_face_landmarks.dat",
                "gaze_method": "pupil_position",
                "left_eye_indices": [36, 37, 38, 39, 40, 41],
                "right_eye_indices": [42, 43, 44, 45, 46, 47]
            },
            "camera": {
                "device_id": 0,
                "width": 640,
                "height": 480,
                "fps": 30
            },
            "gaze_detection": {
                "left_threshold": 0.35,
                "right_threshold": 0.65,
                "binary_threshold": 70,
                "min_contour_area": 10
            },
            "ui": {
                "show_eye_regions": True,
                "show_gaze_direction": True,
                "font_scale": 1.0,
                "font_thickness": 2,
                "eye_region_color": [255, 0, 0],
                "gaze_text_color": [0, 255, 0],
                "uncertain_color": [0, 0, 255]
            },
            "logging": {
                "level": "INFO",
                "file": "logs/gaze_estimation.log",
                "max_file_size": "10MB",
                "backup_count": 5
            },
            "performance": {
                "use_gpu": False,
                "skip_frames": 0,
                "max_faces": 5
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a configuration value using dot notation.
        
        Args:
            key: Configuration key in dot notation (e.g., 'model.face_detector')
            default: Default value if key is not found
            
        Returns:
            Configuration value or default
        """
        keys = key.split('.')
        value = self._config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> None:
        """
        Set a configuration value using dot notation.
        
        Args:
            key: Configuration key in dot notation
            value: Value to set
        """
        keys = key.split('.')
        config = self._config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self, path: Optional[str] = None) -> None:
        """
        Save current configuration to file.
        
        Args:
            path: Path to save configuration. If None, uses current config path.
        """
        save_path = path or self.config_path
        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'w') as file:
                yaml.dump(self._config, file, default_flow_style=False, indent=2)
            logger.info(f"Configuration saved to {save_path}")
        except Exception as e:
            logger.error(f"Error saving configuration: {e}")
    
    def update_from_env(self) -> None:
        """Update configuration from environment variables."""
        env_mappings = {
            'GAZE_CAMERA_DEVICE_ID': 'camera.device_id',
            'GAZE_LOG_LEVEL': 'logging.level',
            'GAZE_USE_GPU': 'performance.use_gpu',
            'GAZE_FACE_DETECTOR': 'model.face_detector'
        }
        
        for env_var, config_key in env_mappings.items():
            value = os.getenv(env_var)
            if value is not None:
                # Convert string values to appropriate types
                if config_key in ['camera.device_id', 'performance.skip_frames', 'performance.max_faces']:
                    value = int(value)
                elif config_key in ['performance.use_gpu', 'ui.show_eye_regions', 'ui.show_gaze_direction']:
                    value = value.lower() in ('true', '1', 'yes', 'on')
                elif config_key in ['gaze_detection.left_threshold', 'gaze_detection.right_threshold']:
                    value = float(value)
                
                self.set(config_key, value)
                logger.info(f"Updated {config_key} from environment: {value}")


# Global configuration instance
config = Config()
