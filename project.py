import cv2
import numpy as np
import threading
import requests
from flask import Flask, Response

# YOLO settings
CONFIDENCE_THRESHOLD = 0.5
NMS_THRESHOLD = 0.3

# Model files
YOLO_CFG = "yolov3.cfg"
YOLO_WEIGHTS = "yolov3.weights"
COCO_NAMES = "coco.names"

# Load class labels
with open(COCO_NAMES, "r") as f:
    class_names = [line.strip() for line in f.readlines()]

# Load YOLO model
net = cv2.dnn.readNet(YOLO_WEIGHTS, YOLO_CFG)
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# Flask app
app = Flask(__name__)

# URL of the camera feed
CAMERA_URL = "http://172.20.10.10/cam-hi.jpg"


def get_frame_from_url():
    """ Fetches a frame from the given camera URL """
    try:
        response = requests.get(CAMERA_URL, stream=True, timeout=5)
        if response.status_code == 200:
            arr = np.asarray(bytearray(response.content), dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            return frame
    except requests.exceptions.RequestException as e:
        print(f"Error fetching frame: {e}")
    return None


def detect_objects(frame):
    """ Detect objects using YOLOv3 """
    if frame is None:
        return None

    height, width, _ = frame.shape
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(output_layers)

    boxes, confidences, class_ids = [], [], []

    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            if confidence > CONFIDENCE_THRESHOLD:
                center_x, center_y, w, h = (detection[:4] * np.array([width, height, width, height])).astype("int")
                x = int(center_x - (w / 2))
                y = int(center_y - (h / 2))

                boxes.append([x, y, int(w), int(h)])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, CONFIDENCE_THRESHOLD, NMS_THRESHOLD)

    if len(indices) > 0 and isinstance(indices, np.ndarray):
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            label = f"{class_names[class_ids[i]]}: {confidences[i]:.2f}"
            color = (0, 255, 0)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return frame


def generate_frames():
    """ Continuously capture frames from the URL and apply YOLO object detection """
    while True:
        frame = get_frame_from_url()
        if frame is not None:
            frame = detect_objects(frame)
            _, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


@app.route('/')
def index():
    """ Main page with video stream """
    return "<h1>Live Object Detection</h1><img src='/video_feed' width='640'>"


@app.route('/video_feed')
def video_feed():
    """ Route for video streaming """
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    threading.Thread(target=lambda: app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)).start()
