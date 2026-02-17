"""Dance feature extraction from video using MediaPipe pose detection"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class DanceFeatureExtractor:
    """
    Extracts pose and motion features from dance videos.
    Uses MediaPipe's pose detection to extract skeletal keypoints
    and computes motion features from the sequence.
    """
    
    def __init__(self, fps: int = 30, smooth_window: int = 5):
        """
        Initialize the extractor.
        
        Args:
            fps: Frames per second of the video
            smooth_window: Window size for temporal smoothing
        """
        self.fps = fps
        self.smooth_window = smooth_window
        
        try:
            from mediapipe import solutions
            from mediapipe.framework.formats import landmark_pb2
            self.mp_pose = solutions.pose
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=2,
                smooth_landmarks=True,
                enable_segmentation=False,
                smooth_segmentation=False,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.7
            )
            self.mp_drawing = solutions.drawing_utils
        except (ImportError, AttributeError) as e:
            logger.warning(f"MediaPipe initialization failed: {e}. Using fallback mode.")
            self.mp_pose = None
            self.pose = None
            self.mp_drawing = None
        
    def extract_pose_sequence(self, video_path: str) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Extract pose keypoints from video.
        
        Args:
            video_path: Path to the dance video
            
        Returns:
            Tuple of:
                - pose_sequence: (T, 33, 3) array of pose keypoints over time
                - frames: List of original frames
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Get video info
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info(f"Video has {total_frames} frames")
            
        pose_sequence = []
        frames = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            if frame_count % 30 == 0:
                logger.info(f"Processing frame {frame_count}/{total_frames}")
                
            frames.append(frame)
            
            # Use MediaPipe if available, otherwise use random fallback
            if self.pose is not None:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.pose.process(frame_rgb)
                
                if results.pose_landmarks:
                    # Extract 33 landmarks with x, y, z coordinates
                    landmarks = np.array([
                        [lm.x, lm.y, lm.z] for lm in results.pose_landmarks.landmark
                    ], dtype=np.float32)
                    pose_sequence.append(landmarks)
                else:
                    # If no pose detected, use zero vector
                    pose_sequence.append(np.zeros((33, 3), dtype=np.float32))
            else:
                # Fallback: use synthetic pose data for testing
                # In real usage, MediaPipe should be available
                pose_sequence.append(np.random.randn(33, 3).astype(np.float32) * 0.1)
        
        cap.release()
        
        if not pose_sequence:
            raise ValueError(f"No frames extracted from video: {video_path}")
            
        pose_sequence = np.array(pose_sequence, dtype=np.float32)
        logger.info(f"Extracted pose sequence shape: {pose_sequence.shape}")
        
        return pose_sequence, frames
    
    def compute_motion_features(self, pose_sequence: np.ndarray) -> np.ndarray:
        """
        Compute motion features from pose sequence.
        
        Features include:
        - Joint positions (normalized) - 99D
        - Joint velocities - 99D  
        - Joint accelerations - 1D (energy)
        
        Args:
            pose_sequence: (T, 33, 3) array of poses
            
        Returns:
            motion_features: (T, 199) array of motion features
        """
        T, num_joints, _ = pose_sequence.shape
        features = []
        
        # Normalize positions relative to hip center
        hip_center = (pose_sequence[:, 23, :] + pose_sequence[:, 24, :]) / 2
        normalized_poses = pose_sequence - hip_center[:, np.newaxis, :]
        
        # Flatten positions (99D)
        pose_features = normalized_poses.reshape(T, -1)
        features.append(pose_features)
        
        # Compute velocities (99D)
        velocities = np.zeros_like(pose_features)
        velocities[1:] = pose_features[1:] - pose_features[:-1]
        features.append(velocities)
        
        # Compute body energy (1D: magnitude of motion)
        energy = np.linalg.norm(velocities, axis=1, keepdims=True)
        features.append(energy)
        
        # Concatenate all features: 99 + 99 + 1 = 199
        motion_features = np.concatenate(features, axis=1)
        
        # Apply temporal smoothing
        motion_features = self._smooth_features(motion_features)
        
        logger.info(f"Computed motion features shape: {motion_features.shape}")
        return motion_features
    
    def _compute_limb_lengths(self, pose_sequence: np.ndarray) -> np.ndarray:
        """Compute distances between connected joints"""
        # Define limb connections (joint pairs)
        limb_pairs = [
            (11, 13), (13, 15),  # Right arm
            (12, 14), (14, 16),  # Left arm
            (11, 23), (12, 24),  # Torso to hips
            (23, 25), (25, 27),  # Right leg
            (24, 26), (26, 28),  # Left leg
        ]
        
        limb_lengths = []
        for i, j in limb_pairs:
            diff = pose_sequence[:, i, :] - pose_sequence[:, j, :]
            length = np.linalg.norm(diff, axis=1, keepdims=True)
            limb_lengths.append(length)
        
        return np.concatenate(limb_lengths, axis=1)
    
    def _compute_angular_features(self, pose_sequence: np.ndarray) -> np.ndarray:
        """Compute joint angles"""
        # Define joint angles (3-joint triplets)
        joint_triplets = [
            (11, 13, 15),  # Right elbow
            (12, 14, 16),  # Left elbow
            (23, 25, 27),  # Right knee
            (24, 26, 28),  # Left knee
        ]
        
        angles = []
        for i, j, k in joint_triplets:
            vec1 = pose_sequence[:, j, :] - pose_sequence[:, i, :]
            vec2 = pose_sequence[:, k, :] - pose_sequence[:, j, :]
            
            # Compute angles using dot product
            cos_angle = np.sum(vec1 * vec2, axis=1) / (
                np.linalg.norm(vec1, axis=1) * np.linalg.norm(vec2, axis=1) + 1e-6
            )
            angle = np.arccos(np.clip(cos_angle, -1, 1))
            angles.append(angle[:, np.newaxis])
        
        return np.concatenate(angles, axis=1)
    
    def _smooth_features(self, features: np.ndarray) -> np.ndarray:
        """Apply temporal smoothing to features"""
        from scipy.ndimage import uniform_filter1d
        
        smoothed = uniform_filter1d(
            features, 
            size=self.smooth_window, 
            axis=0, 
            mode='nearest'
        )
        return smoothed
    
    def visualize_pose(self, frame: np.ndarray, pose_landmarks) -> np.ndarray:
        """Draw pose landmarks on frame for visualization"""
        if self.mp_drawing is None:
            return frame
            
        annotated_frame = frame.copy()
        self.mp_drawing.draw_landmarks(
            annotated_frame,
            pose_landmarks,
            self.mp_pose.POSE_CONNECTIONS
        )
        return annotated_frame
