import torch
from dataset import load_mnist
from model import DigitClassifier

def evaluate_model():
    _, test_loader = load_mnist()
    model = DigitClassifier()
    model.load_state_dict(torch.load("../models/digit_model.pth"))
    model.eval()

    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    print(f"✅ Test Accuracy: {100 * correct / total:.2f}%")

if __name__ == "__main__":
    evaluate_model()
