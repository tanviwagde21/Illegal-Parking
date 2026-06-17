import cv2
import numpy as np
from ultralytics import YOLO
import time
import math

# --- Configuration ---
VIDEO_SOURCE = r"venv\my_parking_video.mp4" 
MODEL_NAME = "yolov8n.pt" 

# Time (in seconds) a vehicle must be completely stationary to be considered "parked"
TIME_TO_PARK = 3.0 

# Max pixel movement allowed over the time period to still be considered "stationary"
STATIONARY_THRESHOLD = 15.0

# Classes to track: 2 (car), 3 (motorcycle), 5 (bus), 7 (truck), 
# 67 (cell phone) -> YOLO struggles with top-down views and thinks cars are cell phones!
VEHICLE_CLASSES = [2, 3, 5, 7, 67]

def main():
    print(f"Loading YOLO model: {MODEL_NAME}...")
    model = YOLO(MODEL_NAME)
    
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print(f"Could not open {VIDEO_SOURCE}. Falling back to webcam...")
        cap = cv2.VideoCapture(0)

    # Dictionary to store tracking data for each vehicle
    # Format -> track_id: {"history": [(x, y, timestamp), ...], "status": "Moving"}
    vehicle_data = {}

    print("Starting smart parking detection... (Press 'q' to quit)")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("End of video stream.")
            break

        # Run YOLO inference with tracking
        results = model.track(frame, persist=True, classes=VEHICLE_CLASSES, conf=0.15, verbose=False)
        
        current_time = time.time()
        ids_this_frame = set()

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()

            for box, track_id in zip(boxes, track_ids):
                ids_this_frame.add(track_id)
                x1, y1, x2, y2 = map(int, box)
                
                # Calculate center and dimensions
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                width = x2 - x1
                height = y2 - y1
                
                # Aspect ratio (width / height)
                # For vertical cars (correct in this lot): ratio ~ 0.5
                # For horizontal cars (driving/wrong): ratio ~ 2.0
                # For diagonal cars (crooked): ratio ~ 1.0
                aspect_ratio = width / height if height > 0 else 0

                # Initialize vehicle data if new
                if track_id not in vehicle_data:
                    vehicle_data[track_id] = {
                        "history": [],
                        "status": "Moving",
                        "color": (255, 255, 255) # White
                    }
                
                # Add current position and time to history
                history = vehicle_data[track_id]["history"]
                history.append((cx, cy, current_time))
                
                # Remove history older than TIME_TO_PARK to check recent movement
                history = [pos for pos in history if current_time - pos[2] <= TIME_TO_PARK]
                vehicle_data[track_id]["history"] = history

                status = "Moving"
                color = (255, 255, 0) # Cyan for moving

                # If we have enough history to determine if it's stationary
                if len(history) > 1 and (current_time - history[0][2]) >= (TIME_TO_PARK - 0.5):
                    # Calculate distance moved between oldest point in memory and current point
                    old_cx, old_cy, _ = history[0]
                    distance_moved = math.hypot(cx - old_cx, cy - old_cy)

                    if distance_moved < STATIONARY_THRESHOLD:
                        # Vehicle is parked! Now check HOW it is parked based on aspect ratio
                        # Since all spots in your video are vertical, a correctly parked car should be tall (height > width)
                        if aspect_ratio < 0.75:
                            status = "Parked Correctly"
                            color = (0, 255, 0) # Green
                        else:
                            # If it's boxy (diagonal) or wide (horizontal), it's parked incorrectly!
                            status = "PARKED INCORRECTLY"
                            color = (0, 0, 255) # Red
                    else:
                        status = "Moving"
                        color = (255, 255, 0) # Cyan

                vehicle_data[track_id]["status"] = status
                vehicle_data[track_id]["color"] = color

                # Draw bounding box and labels
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Add a background block to text for better readability
                label = f"{status}"
                (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(frame, (x1, y1 - 20), (x1 + text_w, y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

        # Clean up memory for cars that left the camera view
        for t_id in list(vehicle_data.keys()):
            if t_id not in ids_this_frame:
                del vehicle_data[t_id]

        cv2.imshow("Smart Parking Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
