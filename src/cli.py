"""
Command Line Interface for Gaze Estimation System.

This module provides a command-line interface for the gaze estimation system
with various options for different use cases.
"""

import argparse
import cv2
import numpy as np
import sys
from pathlib import Path
from typing import Optional, List
import json
import time
from loguru import logger

# Add src directory to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from gaze_estimation import GazeEstimationSystem, GazeDirection
from advanced_gaze_estimation import AdvancedGazeEstimator
from config_manager import Config
from synthetic_data_generator import SyntheticGazeGenerator


class GazeEstimationCLI:
    """Command line interface for gaze estimation."""
    
    def __init__(self):
        """Initialize the CLI."""
        self.gaze_system = None
        self.config = None
    
    def setup_logging(self, log_level: str = "INFO") -> None:
        """Setup logging configuration."""
        logger.remove()  # Remove default handler
        logger.add(
            sys.stderr,
            level=log_level,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
        )
    
    def initialize_system(self, config_path: Optional[str] = None, 
                         method: str = "pupil_position") -> bool:
        """
        Initialize the gaze estimation system.
        
        Args:
            config_path: Path to configuration file
            method: Gaze estimation method
            
        Returns:
            True if initialization successful, False otherwise
        """
        try:
            if config_path:
                self.config = Config(config_path)
            else:
                self.config = Config()
            
            # Update method in config
            self.config.set('model.gaze_method', method)
            
            self.gaze_system = GazeEstimationSystem()
            logger.info("Gaze estimation system initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize system: {e}")
            return False
    
    def run_camera_mode(self, camera_id: int = 0, output_file: Optional[str] = None,
                       show_display: bool = True, record_video: bool = False) -> None:
        """
        Run gaze estimation with live camera feed.
        
        Args:
            camera_id: Camera device ID
            output_file: Output file for gaze data
            show_display: Whether to show video display
            record_video: Whether to record video output
        """
        logger.info(f"Starting camera mode with device {camera_id}")
        
        # Open camera
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            logger.error(f"Could not open camera {camera_id}")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Setup video writer if recording
        video_writer = None
        if record_video:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            video_writer = cv2.VideoWriter('gaze_output.avi', fourcc, 30.0, (640, 480))
        
        # Setup data collection
        gaze_data = []
        start_time = time.time()
        frame_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.error("Failed to read from camera")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Process frame
                results = self.gaze_system.process_frame(frame)
                
                # Draw results
                display_frame = self.gaze_system.draw_results(frame, results, [])
                
                # Collect data
                if results:
                    for result in results:
                        gaze_data.append({
                            'timestamp': time.time() - start_time,
                            'frame': frame_count,
                            'direction': result.direction.value,
                            'confidence': result.confidence,
                            'left_eye': result.left_eye_direction.value,
                            'right_eye': result.right_eye_direction.value
                        })
                
                # Display frame
                if show_display:
                    cv2.imshow('Gaze Estimation', display_frame)
                
                # Record video
                if record_video and video_writer:
                    video_writer.write(display_frame)
                
                # Print status
                if frame_count % 30 == 0:  # Every second
                    fps = frame_count / (time.time() - start_time) if time.time() > start_time else 0
                    logger.info(f"Frame {frame_count}, FPS: {fps:.1f}, Gaze samples: {len(gaze_data)}")
                
                frame_count += 1
                
                # Check for exit
                if show_display and cv2.waitKey(1) & 0xFF == 27:  # ESC key
                    break
        
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        
        finally:
            # Cleanup
            cap.release()
            if video_writer:
                video_writer.release()
            if show_display:
                cv2.destroyAllWindows()
            
            # Save data
            if output_file and gaze_data:
                self.save_gaze_data(gaze_data, output_file)
            
            logger.info(f"Session completed. Processed {frame_count} frames, collected {len(gaze_data)} gaze samples")
    
    def run_image_mode(self, image_path: str, output_file: Optional[str] = None) -> None:
        """
        Run gaze estimation on a single image.
        
        Args:
            image_path: Path to input image
            output_file: Output file for results
        """
        logger.info(f"Processing image: {image_path}")
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"Could not load image: {image_path}")
            return
        
        # Process image
        results = self.gaze_system.process_frame(image)
        
        # Draw results
        output_image = self.gaze_system.draw_results(image, results, [])
        
        # Save output image
        output_path = Path(image_path).stem + "_gaze_result.jpg"
        cv2.imwrite(output_path, output_image)
        logger.info(f"Result saved to: {output_path}")
        
        # Print results
        if results:
            for i, result in enumerate(results):
                logger.info(f"Face {i+1}: {result.direction.value} (confidence: {result.confidence:.2f})")
        else:
            logger.info("No faces detected")
        
        # Save data
        if output_file and results:
            gaze_data = [{
                'image': image_path,
                'direction': result.direction.value,
                'confidence': result.confidence,
                'left_eye': result.left_eye_direction.value,
                'right_eye': result.right_eye_direction.value
            } for result in results]
            self.save_gaze_data(gaze_data, output_file)
    
    def run_video_mode(self, video_path: str, output_file: Optional[str] = None) -> None:
        """
        Run gaze estimation on a video file.
        
        Args:
            video_path: Path to input video
            output_file: Output file for results
        """
        logger.info(f"Processing video: {video_path}")
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            logger.error(f"Could not open video: {video_path}")
            return
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Video properties: {total_frames} frames at {fps} FPS")
        
        gaze_data = []
        frame_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                results = self.gaze_system.process_frame(frame)
                
                # Collect data
                if results:
                    for result in results:
                        gaze_data.append({
                            'frame': frame_count,
                            'timestamp': frame_count / fps,
                            'direction': result.direction.value,
                            'confidence': result.confidence,
                            'left_eye': result.left_eye_direction.value,
                            'right_eye': result.right_eye_direction.value
                        })
                
                frame_count += 1
                
                # Progress update
                if frame_count % 100 == 0:
                    progress = (frame_count / total_frames) * 100
                    logger.info(f"Progress: {progress:.1f}% ({frame_count}/{total_frames})")
        
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        
        finally:
            cap.release()
            
            # Save data
            if output_file and gaze_data:
                self.save_gaze_data(gaze_data, output_file)
            
            logger.info(f"Video processing completed. Processed {frame_count} frames, collected {len(gaze_data)} gaze samples")
    
    def generate_synthetic_data(self, num_samples: int = 1000, output_dir: str = "data/synthetic") -> None:
        """
        Generate synthetic gaze data.
        
        Args:
            num_samples: Number of samples to generate
            output_dir: Output directory for data
        """
        logger.info(f"Generating {num_samples} synthetic samples...")
        
        generator = SyntheticGazeGenerator()
        
        # Generate dataset
        df = generator.generate_dataset(num_samples=num_samples, output_dir=output_dir)
        
        # Generate test images
        image_paths = generator.generate_test_images(num_images=min(50, num_samples//20), 
                                                  output_dir=f"{output_dir}/images")
        
        logger.info(f"Synthetic data generation completed:")
        logger.info(f"  - Dataset: {len(df)} samples")
        logger.info(f"  - Images: {len(image_paths)} test images")
        logger.info(f"  - Output directory: {output_dir}")
    
    def run_benchmark(self, num_iterations: int = 100) -> None:
        """
        Run performance benchmark.
        
        Args:
            num_iterations: Number of iterations for benchmark
        """
        logger.info(f"Running benchmark with {num_iterations} iterations...")
        
        # Create synthetic test data
        generator = SyntheticGazeGenerator()
        synthetic_face = generator.generate_synthetic_face("center", 0)
        
        # Create test image
        test_image = np.zeros((480, 640), dtype=np.uint8)
        
        # Benchmark different methods
        methods = ["pupil_position", "ensemble", "cnn", "attention"]
        results = {}
        
        for method in methods:
            logger.info(f"Benchmarking {method}...")
            
            # Initialize estimator
            if method == "ensemble":
                estimator = AdvancedGazeEstimator("ensemble")
            else:
                estimator = AdvancedGazeEstimator(method)
            
            # Run benchmark
            start_time = time.time()
            
            for _ in range(num_iterations):
                try:
                    estimator.estimate_gaze(synthetic_face, test_image)
                except Exception as e:
                    logger.warning(f"Method {method} failed: {e}")
                    continue
            
            end_time = time.time()
            
            # Calculate metrics
            total_time = end_time - start_time
            avg_time = total_time / num_iterations
            fps = 1.0 / avg_time if avg_time > 0 else 0
            
            results[method] = {
                'total_time': total_time,
                'avg_time': avg_time,
                'fps': fps,
                'iterations': num_iterations
            }
            
            logger.info(f"{method}: {avg_time*1000:.2f}ms per frame, {fps:.1f} FPS")
        
        # Print summary
        logger.info("\nBenchmark Summary:")
        logger.info("Method           | Avg Time (ms) | FPS")
        logger.info("-" * 40)
        for method, result in results.items():
            logger.info(f"{method:<15} | {result['avg_time']*1000:>11.2f} | {result['fps']:>5.1f}")
    
    def save_gaze_data(self, data: List[dict], output_file: str) -> None:
        """
        Save gaze data to file.
        
        Args:
            data: List of gaze data dictionaries
            output_file: Output file path
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if output_path.suffix.lower() == '.json':
            with open(output_path, 'w') as f:
                json.dump(data, f, indent=2)
        else:
            # Default to CSV
            import pandas as pd
            df = pd.DataFrame(data)
            df.to_csv(output_path, index=False)
        
        logger.info(f"Gaze data saved to: {output_file}")


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Gaze Estimation System CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with live camera
  python cli.py --mode camera --camera-id 0
  
  # Process single image
  python cli.py --mode image --input image.jpg --output results.json
  
  # Process video file
  python cli.py --mode video --input video.mp4 --output results.csv
  
  # Generate synthetic data
  python cli.py --mode synthetic --samples 1000
  
  # Run benchmark
  python cli.py --mode benchmark --iterations 100
        """
    )
    
    # Main arguments
    parser.add_argument('--mode', choices=['camera', 'image', 'video', 'synthetic', 'benchmark'],
                       default='camera', help='Operation mode')
    parser.add_argument('--config', type=str, help='Configuration file path')
    parser.add_argument('--method', choices=['pupil_position', 'cnn', 'attention', 'ensemble'],
                       default='pupil_position', help='Gaze estimation method')
    parser.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       default='INFO', help='Logging level')
    
    # Camera mode arguments
    parser.add_argument('--camera-id', type=int, default=0, help='Camera device ID')
    parser.add_argument('--no-display', action='store_true', help='Disable video display')
    parser.add_argument('--record', action='store_true', help='Record output video')
    
    # File mode arguments
    parser.add_argument('--input', type=str, help='Input file path')
    parser.add_argument('--output', type=str, help='Output file path')
    
    # Synthetic data arguments
    parser.add_argument('--samples', type=int, default=1000, help='Number of synthetic samples')
    parser.add_argument('--output-dir', type=str, default='data/synthetic', help='Output directory')
    
    # Benchmark arguments
    parser.add_argument('--iterations', type=int, default=100, help='Number of benchmark iterations')
    
    args = parser.parse_args()
    
    # Initialize CLI
    cli = GazeEstimationCLI()
    cli.setup_logging(args.log_level)
    
    # Initialize system
    if not cli.initialize_system(args.config, args.method):
        sys.exit(1)
    
    # Run based on mode
    try:
        if args.mode == 'camera':
            cli.run_camera_mode(
                camera_id=args.camera_id,
                output_file=args.output,
                show_display=not args.no_display,
                record_video=args.record
            )
        elif args.mode == 'image':
            if not args.input:
                logger.error("Input file required for image mode")
                sys.exit(1)
            cli.run_image_mode(args.input, args.output)
        elif args.mode == 'video':
            if not args.input:
                logger.error("Input file required for video mode")
                sys.exit(1)
            cli.run_video_mode(args.input, args.output)
        elif args.mode == 'synthetic':
            cli.generate_synthetic_data(args.samples, args.output_dir)
        elif args.mode == 'benchmark':
            cli.run_benchmark(args.iterations)
    
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
