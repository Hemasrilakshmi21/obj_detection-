from flask import Flask, render_template, request, send_from_directory
from ultralytics import YOLO
import os
import uuid
import sys

app = Flask(__name__)

# Load YOLO model
print("Loading YOLO model...", flush=True)
try:
    model = YOLO("yolov8n.pt")  # Standard YOLO model for general object detection
    print(f"Model loaded successfully. Model names: {model.names}", flush=True)
except Exception as e:
    print(f"Error loading model: {str(e)}", flush=True)
    sys.exit(1)

UPLOAD_FOLDER = "uploads"
RESULT_FOLDER = "results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)


@app.route("/", methods=["GET", "POST"])
def home():

    result_image = None
    detections = []

    if request.method == "POST":

        if "image" not in request.files:
            return render_template(
                "index.html",
                error="Please select an image."
            )

        file = request.files["image"]

        if file.filename == "":
            return render_template(
                "index.html",
                error="Please select an image."
            )

        # Save uploaded image
        filename = str(uuid.uuid4()) + "_" + file.filename
        input_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(input_path)

        # Run YOLO detection
        try:
            results = model.predict(
                source=input_path,
                conf=0.1,
                save=False,
                verbose=False
            )

            result = results[0]
            
            print(f"Detection complete. Found {len(result.boxes)} objects", flush=True)

            # Create result image with boxes drawn using save_crop or direct rendering
            output_filename = "result_" + filename
            output_path = os.path.join(RESULT_FOLDER, output_filename)

            # Use OpenCV to save the image with boxes
            import cv2
            # Get the annotated image from result.plot()
            im_array = result.plot()  # BGR numpy array
            
            # Save as JPEG
            cv2.imwrite(output_path, im_array)

            # Get detected objects
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                detections.append({
                    "name": model.names[class_id],
                    "confidence": round(confidence * 100, 2)
                })
            
            print(f"Detections found: {len(detections)}", flush=True)
        except Exception as e:
            print(f"Error during detection: {str(e)}", flush=True)
            import traceback
            traceback.print_exc(file=sys.stdout)
            return render_template(
                "index.html",
                error=f"Detection error: {str(e)}"
            )

        result_image = output_filename

    return render_template(
        "index.html",
        result_image=result_image,
        detections=detections
    )


@app.route("/results/<filename>")
def results(filename):
    return send_from_directory(RESULT_FOLDER, filename)


if __name__ == "__main__":
    app.run(
        debug=False,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000))
    )