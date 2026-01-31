import torch
from torchvision import transforms
from PIL import Image
from model import DigitClassifier

def predict_image(image_path):
    model = DigitClassifier()
    model.load_state_dict(torch.load("../models/digit_model.pth"))
    model.eval()

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    image = Image.open(image_path).convert("L")
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)
    print(f"✅ Predicted Digit: {predicted.item()}")

if __name__ == "__main__":
    predict_image("sample_digits.png")
