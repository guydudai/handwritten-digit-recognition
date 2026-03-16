import gradio as gr
from PIL import Image
import numpy as np
import io
import base64
import processImage

# נניח שיש לך פונקציה מוכנה בשם predict_digit
# היא מקבלת תמונה (PIL Image או numpy array) ומחזירה את המספר החזוי
# לדוגמה:
# def predict_digit(image: np.ndarray) -> int:
#     ...

def convert_to_image(data):
    if data is None:
        return None
    # Handle Gradio Sketchpad dict input
    if isinstance(data, dict) and "composite" in data:
        data = data["composite"]
    if isinstance(data, Image.Image):
        return data
    if isinstance(data, np.ndarray):
        return Image.fromarray(data.astype('uint8'))
    if isinstance(data, str):
        if data.startswith("data:image"):
            header, data = data.split(",", 1)
        img_bytes = base64.b64decode(data)
        return Image.open(io.BytesIO(img_bytes))
    return None

def predict_from_sketch(image):
    print("DEBUG: Received from Sketchpad:", type(image), image)
    img = convert_to_image(image)
    if img is None:
        return "אין ציור"
    # המרה ל-28x28 גרייסקל, בהתאם למודל
    img = img.convert("L")
    img = img.resize((28, 28))
    prediction = processImage.predict_digit(img)
    return prediction

with gr.Blocks() as app:
    gr.Markdown("## צייר מספר (0-9) עם העכבר!")
    
    with gr.Row():
        sketch = gr.Sketchpad(label="ציור שלך")
        output = gr.Label(label="המספר החזוי")
    
    predict_btn = gr.Button("נבא מספר")
    predict_btn.click(fn=predict_from_sketch, inputs=sketch, outputs=output)

app.launch()

