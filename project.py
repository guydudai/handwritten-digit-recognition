import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import datasets, transforms
import downloadImages  # משתמש בדיוק כמו בקוד שלך

# 1) Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# 2) Device
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# 3) Data augmentation – הגברת דאטה מלאכותית
train_transform = transforms.Compose([
    transforms.RandomRotation(10),               # סיבוב קל
    transforms.RandomAffine(0, translate=(0.1, 0.1)),  # הזזה
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# 4) Load data (כמו בקוד שלך)
train_ds = downloadImages.mnist_train
test_ds = downloadImages.mnist_test

# 5) אם רוצים לשלב dataset נוסף (EMNIST) לדאטה יותר גדול:
# from torchvision.datasets import EMNIST
# extra_ds = EMNIST(root="data", split="digits", download=True, train=True, transform=train_transform)
# train_ds = ConcatDataset([train_ds, extra_ds])

# העתק transform ל-train_ds כדי להפעיל Data Augmentation
train_ds.transform = train_transform
test_ds.transform = test_transform

BATCH = 64
train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=0)

# 6) Define deeper MLP model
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

# 7) Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)  # הורדת lr אחרי כל epoch

# 8) Training + Evaluation
EPOCHS = 30

def train_one_epoch():
    model.train()
    total, correct, running_loss = 0, 0, 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return running_loss/total, correct/total

@torch.no_grad()
def evaluate():
    model.eval()
    total, correct, running_loss = 0, 0, 0.0
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        running_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return running_loss/total, correct/total

# Training loop
for epoch in range(1, EPOCHS+1):
    tr_loss, tr_acc = train_one_epoch()
    te_loss, te_acc = evaluate()
    print(f"Epoch {epoch:02d} | "
          f"train loss {tr_loss:.4f} acc {tr_acc:.3f} | "
          f"test loss {te_loss:.4f} acc {te_acc:.3f} | "
          f"lr {optimizer.param_groups[0]['lr']:.6f}")
    scheduler.step()

# 9) Save the trained model
torch.save(model.state_dict(), "model")
print("Model saved as model")
