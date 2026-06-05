import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from model import EfficientNetWithAttention

MODEL_PATH = "best_model.pth"
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["Healthy (CORAL)", "Bleached (CORAL_BL)"]

def get_risk_level(bleached_prob):
    if bleached_prob < 0.40:
        return "LOW RISK"
    elif bleached_prob < 0.70:
        return "MODERATE RISK"
    else:
        return "HIGH RISK"

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)

    model = EfficientNetWithAttention(num_classes=2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    with torch.no_grad():
        outputs = model(image)
        probs = F.softmax(outputs, dim=1)

    predicted_class = torch.argmax(probs, dim=1).item()
    confidence = probs[0][predicted_class].item()
    bleached_prob = probs[0][1].item()

    risk_level = get_risk_level(bleached_prob)

    print("\n--- Coral Health Assessment ---")
    print(f"Prediction       : {CLASS_NAMES[predicted_class]}")
    print(f"Confidence       : {confidence * 100:.2f}%")
    print(f"Health Risk Level: {risk_level}")
if __name__ == "__main__":
    image_path = input("Enter path to coral image: ")
    predict(image_path)
