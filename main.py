# main.py
import argparse
import cv2
import numpy as np
import os
import time
import tkinter as tk
from vehicle_detection.detector import VehicleDetector
from vehicle_detection.emergency_detector import EmergencyDetector
from traffic_control.signal_controller import SignalController

def get_screen_resolution():
    """Detect screen width/height using Tkinter."""
    try:
        root = tk.Tk()
        root.withdraw()
        return root.winfo_screenwidth(), root.winfo_screenheight()
    except:
        return 1280, 720  # fallback

def draw_signal_icon(img, lane_idx, state, x, y):
    """Draw traffic signal icon (circle) with label."""
    if state == "GREEN":
        color = (0,255,0)
    elif state == "YELLOW":
        color = (0,255,255)
    else:
        color = (0,0,255)

    cv2.circle(img, (x, y), 20, color, -1)
    cv2.putText(img, f"Lane {lane_idx}", (x-30, y+50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

def select_images():
    """Show all images in root folder and let user pick 4."""
    all_images = [f for f in os.listdir(".") if f.lower().endswith((".jpg", ".png"))]
    if len(all_images) < 4:
        raise ValueError("⚠️ Need at least 4 images in the root folder!")

    print("\n📂 Available images in root folder:")
    for i, img in enumerate(all_images):
        print(f"{i}: {img}")

    print("\n👉 Select 4 images by entering their numbers (separated by space):")
    indices = list(map(int, input("Your choice: ").split()))
    if len(indices) != 4:
        raise ValueError("⚠️ You must choose exactly 4 images!")

    selected = [all_images[i] for i in indices]
    print(f"\n✅ Selected lanes: {selected}")
    return selected

def main():
    # Let user select any 4 images
    images = select_images()

    # Initialize YOLO detector
    detector = VehicleDetector(
        yolo_model_path="yolov8n.pt",
        device="cpu",
        lane_polygons=None,
        classes=["car","bus","truck","motorbike","bicycle",
                 "ambulance","fire truck","police car"],
        single_lane_mode=True
    )

    emergency_detector = EmergencyDetector()
    controller = SignalController(num_lanes=4)

    visuals = []
    lane_counts = {}
    emergency_flags = {}

    # Process each lane image
    for idx, path in enumerate(images):
        frame = cv2.imread(path)
        if frame is None:
            print(f"⚠️ Could not load {path}")
            lane_counts[idx] = 0
            emergency_flags[idx] = False
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
        else:
            detections, counts = detector.detect(frame)
            lane_counts[idx] = sum(counts.values())
            emergencies = emergency_detector.detect_emergencies(frame, detections)
            emergency_flags[idx] = any(emergencies.values())
            frame = detector.draw_overlay(frame, detections, counts, active_lane=None)
        visuals.append(frame)

    # Resize images
    target_w, target_h = 480, 360
    visuals_resized = [cv2.resize(v, (target_w, target_h)) for v in visuals]

    # Get screen size
    screen_w, screen_h = get_screen_resolution()

    print("\n🚦 Starting continuous simulation... Press 'q' to quit.")

    while True:
        # Update controller
        phase = controller.update(lane_counts, emergency_flags)

        # Add labels
        frames_with_labels = []
        for idx, v in enumerate(visuals_resized):
            frame_copy = v.copy()
            cv2.putText(frame_copy, f"Lane {idx}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            frames_with_labels.append(frame_copy)

        # Combine into 2x2 grid
        top_row = np.hstack((frames_with_labels[0], frames_with_labels[1]))
        bottom_row = np.hstack((frames_with_labels[2], frames_with_labels[3]))
        dashboard = np.vstack((top_row, bottom_row))

        # Add banner
        banner_h = 150
        dashboard = np.vstack((np.zeros((banner_h, dashboard.shape[1], 3), dtype=np.uint8), dashboard))

        cv2.putText(dashboard,
                    f"Active Lane: {phase.lane} | Phase: {phase.state} | Remain: {phase.remaining_s:.1f}s",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50, 255, 50), 2)

        # Draw signal icons
        x_start, spacing = 100, 250
        for i in range(4):
            state = phase.state if i == phase.lane else "RED"
            draw_signal_icon(dashboard, i, state, x_start + i*spacing, 100)

        # Resize to screen
        dashboard = cv2.resize(dashboard, (screen_w, screen_h))

        # Show
        cv2.imshow("Traffic Dashboard", dashboard)

        if cv2.waitKey(100) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
