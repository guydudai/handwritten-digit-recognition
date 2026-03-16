# Handwritten Digit Recognition

A deep learning project that recognizes handwritten digits (0-9) using a PyTorch MLP model trained on the MNIST dataset, with an interactive Gradio web interface for drawing and predicting digits in real time.

## Features

- **MLP Model** — Multi-layer perceptron with dropout and data augmentation, trained for 30 epochs on MNIST
- **Interactive UI** — Draw digits on a sketchpad and get instant predictions via Gradio
- **Preprocessing Pipeline** — Automatic grayscale conversion, resizing, and normalization

## Project Structure

```
├── app.py              # Gradio web app for drawing and predicting digits
├── project.py          # Model training script
├── processImage.py     # Image preprocessing and inference
├── downloadImages.py   # MNIST dataset download utility
├── extend_gz.py        # Data extraction utility
├── model.pth           # Trained model weights
└── data/               # MNIST dataset
```

## Setup

```bash
pip install torch torchvision gradio pillow numpy
```

## Usage

**Train the model:**
```bash
python project.py
```

**Run the web app:**
```bash
python app.py
```

Then open the Gradio interface in your browser, draw a digit, and click predict.

## Tech Stack

- Python
- PyTorch
- Gradio
- Torchvision (MNIST)
