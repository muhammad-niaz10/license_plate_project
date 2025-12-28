
import gradio as gr
from ultralytics import YOLO
from PIL import Image

# Load your trained YOLO model
model = YOLO("LICENSE_PLATE_DETECTION_MODEL.pt")

def detect_license_plate(image):
    results = model(image)
    output_image = Image.fromarray(results[0].plot())
    return output_image

app = gr.Interface(
    fn=detect_license_plate,
    inputs=gr.Image(type="pil"),
    outputs=gr.Image(type="pil"),
    title="License Plate Detection",
    description="Upload an image and the system will detect license plates automatically."
)

app.launch()
