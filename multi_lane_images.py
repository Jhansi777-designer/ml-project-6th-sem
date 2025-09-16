import cv2
from vehicle_detection.detector import VehicleDetector
from vehicle_detection.emergency_detector import EmergencyDetector
from traffic_control.signal_controller import SignalController

# Paths to 4 images (one per lane)
images = [
    "lane0.jpg",
    "lane1.jpg",
    "lane2.jpg",
    "lane3.jpg"
]

# Initialize detector, emergency detector, and signal controller
detector = VehicleDetector(yolo_model_path="yolov8n.pt", device="cpu")
emergency_detector = EmergencyDetector()
controller = SignalController(num_lanes=4)

lane_counts = {}
emergency_flags = {}

# Process each lane image
for idx, path in enumerate(images):
    frame = cv2.imread(path)
    if frame is None:
        print(f"⚠️ Could not read {path}")
        continue

    # Detect vehicles
    detections, counts = detector.detect(frame)

    # Since this image = 1 lane only → get count
    lane_counts[idx] = sum(counts.values())

    # Detect emergencies
    emergencies = emergency_detector.detect_emergencies(frame, detections)
    emergency_flags[idx] = any(emergencies.values())

    # Draw overlay for visualization
    vis = detector.draw_overlay(frame, detections, counts, active_lane=None)
    cv2.putText(vis, f"Lane {idx}", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

    cv2.imshow(f"Lane {idx}", vis)

# Decide which lane gets green
phase = controller.update(lane_counts, emergency_flags)

print("\n🚦 Traffic Signal Decision:")
print(f"Active Lane: {phase.lane}, Phase: {phase.state}, Time: {phase.remaining_s:.1f}s")

print("\n📊 Lane Summary:")
for i in range(4):
    print(f"Lane {i}: Vehicles={lane_counts.get(i,0)}, Emergency={emergency_flags.get(i,False)}")

cv2.waitKey(0)
cv2.destroyAllWindows()
