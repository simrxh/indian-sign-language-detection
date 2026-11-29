
import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 1. Load dataset
df = pd.read_csv("dataset/isl_landmarks.csv")

X = df.drop(columns=["label", "num_hands"]).values.astype(np.float32)
y = df["label"].values

# 2. Encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# 3. Split data before scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Normalize data using training data only
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Convert to PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=64,
    shuffle=True
)

# 6. Define neural network
class SignLanguageModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(126, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.network(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = len(encoder.classes_)

model = SignLanguageModel(num_classes).to(device)

# 7. Handle class imbalance
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train.numpy()),
    y=y_train.numpy()
)

weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 8. Train model
epochs = 35

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for inputs, labels in train_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch + 1}/{epochs} "
        f"| Loss: {total_loss / len(train_loader):.4f}"
    )

# 9. Evaluate model
model.eval()

with torch.no_grad():
    predictions = model(X_test.to(device)).argmax(dim=1).cpu().numpy()

y_true = y_test.numpy()

print("\nTEST ACCURACY:")
print(f"{accuracy_score(y_true, predictions) * 100:.2f}%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_true,
    predictions,
    labels=np.arange(num_classes),
    target_names=encoder.classes_,
    zero_division=0
))

# 10. Save confusion matrix
os.makedirs("results", exist_ok=True)
cm = confusion_matrix(y_true, predictions)
pd.DataFrame(
    cm,
    index=encoder.classes_,
    columns=encoder.classes_
).to_csv("results/confusion_matrix.csv")

# 11. Save trained model and preprocessing objects
os.makedirs("models", exist_ok=True)

torch.save(model.state_dict(), "models/isl_model.pth")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(encoder, "models/label_encoder.pkl")

print("\nModel saved successfully!")
print("Device used:", device)
print("Classes:", list(encoder.classes_))
