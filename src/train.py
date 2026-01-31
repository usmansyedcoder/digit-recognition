import torch
import torch.nn as nn
import torch.optim as optim
from dataset import load_mnist
from model import DigitClassifier

def train_model():
    train_loader, test_loader = load_mnist()
    model = DigitClassifier()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 5
    for epoch in range(epochs):
        total_loss = 0
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader)}")

    torch.save(model.state_dict(), "../models/digit_model.pth")
    print("✅ Model saved to models/digit_model.pth")

if __name__ == "__main__":
    train_model()
