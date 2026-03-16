import torch, torch.nn as nn
from torchvision import transforms
from PIL import Image

# 1) Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# 2) הגדרת המודל בדיוק כמו קודם
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28*28, 256),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 10)
).to(device)

# 3) טוענים משקולות
model.load_state_dict(torch.load("model", map_location=device))
model.eval()

# 4) טרנספורמציה – להמיר תמונה ל־28x28 grayscale + טנסור
transform = transforms.Compose([
    transforms.Grayscale(),          # מבטיח ערוץ יחיד
    transforms.Resize((28, 28)),     # משנה גודל
    transforms.ToTensor(),           # לפורמט [0,1]
    # transforms.Normalize((0.5,), (0.5,))  # נרמול (כמו שעושים לרוב ל־MNIST)
])

def predict_digit(img):
    # img is a PIL Image object
    x = transform(img).unsqueeze(0).to(device)   # batch size = 1
    #print(x)
    for i in range(len(x)):
        x[i] = 1 - x[i]
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=1).item()
    return pred
# דוגמה לשימוש


