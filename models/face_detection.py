import cv2
import numpy as np
import mediapipe as mp
from typing import List, Tuple, Optional

class MediaPipeFaceDetector:
    """
    Fast and accurate face detection using MediaPipe
    Much faster and more accurate than Haar Cascade
    """
    def __init__(self, min_detection_confidence: float = 0.7, model_selection: int = 0):
        """
        Initialize MediaPipe face detector
        
        Args:
            min_detection_confidence: Minimum confidence for face detection (0.0-1.0)
            model_selection: 0 for short-range model (2 meters), 1 for full-range model (5 meters)
        """
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Initialize face detection model
        self.face_detection = self.mp_face_detection.FaceDetection(
            min_detection_confidence=min_detection_confidence,
            model_selection=model_selection
        )
        
        print(f"MediaPipe Face Detector initialized:")
        print(f"   Min confidence: {min_detection_confidence}")
        print(f"   Model: {'Short-range (2m)' if model_selection == 0 else 'Full-range (5m)'}")
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in image
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            List of face bounding boxes as (x, y, width, height)
        """
        # Convert BGR to RGB for MediaPipe
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process image
        results = self.face_detection.process(rgb_image)
        
        faces = []
        if results.detections:
            h, w = image.shape[:2]
            
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                
                # Convert relative coordinates to absolute
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)
                
                # Ensure coordinates are within image bounds
                x = max(0, x)
                y = max(0, y)
                width = min(width, w - x)
                height = min(height, h - y)
                
                faces.append((x, y, width, height))
        
        return faces
    
    def detect_faces_with_landmarks(self, image: np.ndarray) -> Tuple[List[Tuple[int, int, int, int]], List]:
        """
        Detect faces with key landmarks
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Tuple of (face_boxes, landmarks)
        """
        # Convert BGR to RGB for MediaPipe
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process image
        results = self.face_detection.process(rgb_image)
        
        faces = []
        landmarks = []
        
        if results.detections:
            h, w = image.shape[:2]
            
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                
                # Convert relative coordinates to absolute
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)
                
                # Ensure coordinates are within image bounds
                x = max(0, x)
                y = max(0, y)
                width = min(width, w - x)
                height = min(height, h - y)
                
                faces.append((x, y, width, height))
                
                # Extract key landmarks (eyes, nose, mouth, ears)
                face_landmarks = []
                if detection.location_data.relative_keypoints:
                    for landmark in detection.location_data.relative_keypoints:
                        lm_x = int(landmark.x * w)
                        lm_y = int(landmark.y * h)
                        face_landmarks.append((lm_x, lm_y))
                
                landmarks.append(face_landmarks)
        
        return faces, landmarks
    
    def draw_detections(self, image: np.ndarray, faces: List[Tuple[int, int, int, int]], 
                       color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> np.ndarray:
        """
        Draw face detection boxes on image
        
        Args:
            image: Input image
            faces: List of face bounding boxes
            color: Box color (BGR)
            thickness: Box line thickness
            
        Returns:
            Image with drawn boxes
        """
        result_image = image.copy()
        
        for (x, y, w, h) in faces:
            cv2.rectangle(result_image, (x, y), (x + w, y + h), color, thickness)
            
            # Add confidence text if available
            cv2.putText(result_image, "Face", (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return result_image
    
    def close(self):
        """Clean up resources"""
        if hasattr(self, 'face_detection'):
            self.face_detection.close()


class HaarCascadeFaceDetector:
    """
    Legacy Haar Cascade face detector (kept for compatibility)
    """
    def __init__(self, cascade_path: str = None):
        """Initialize Haar Cascade face detector"""
        if cascade_path is None:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.face_cascade.empty():
            raise ValueError(f"Could not load Haar cascade from {cascade_path}")
        
        print("Haar Cascade Face Detector initialized (Legacy)")
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using Haar Cascade"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        return [(x, y, w, h) for (x, y, w, h) in faces]


# Default detector - use MediaPipe for best performance
def FaceDetector(detector_type: str = "mediapipe", **kwargs):
    """
    Factory function to create face detector
    
    Args:
        detector_type: "mediapipe" or "haar"
        **kwargs: Additional arguments for the detector
        
    Returns:
        Face detector instance
    """
    if detector_type.lower() == "mediapipe":
        return MediaPipeFaceDetector(**kwargs)
    elif detector_type.lower() == "haar":
        return HaarCascadeFaceDetector(**kwargs)
    else:
        raise ValueError(f"Unknown detector type: {detector_type}")


# For backward compatibility
class ImprovedAdaBoostFaceDetector:
    """Deprecated - use MediaPipeFaceDetector instead"""
    def __init__(self, *args, **kwargs):
        print("Warning: ImprovedAdaBoostFaceDetector is deprecated.")
        print("Using MediaPipeFaceDetector instead...")
        self.detector = MediaPipeFaceDetector()
    
    def detect_faces(self, image):
        return self.detector.detect_faces(image)