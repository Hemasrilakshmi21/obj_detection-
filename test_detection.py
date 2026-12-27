from ultralytics import YOLO
from pathlib import Path

# Load model
print("Loading model...")
model = YOLO("yolov8n.pt")

# Test image path
test_image = "vehicle-traffic-object-detection-test-image.jpg"

# Run detection
print(f"\nRunning detection on {test_image}...")
results = model.predict(source=test_image, conf=0.1, save=True)

# Print results
result = results[0]
print(f"\nNumber of detections: {len(result.boxes)}")

if len(result.boxes) > 0:
    print("\nDetected objects:")
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        print(f"  - {model.names[class_id]}: {confidence*100:.2f}%")
else:
    print("No objects detected!")

print(f"\nResults saved to: runs/detect/predict")
