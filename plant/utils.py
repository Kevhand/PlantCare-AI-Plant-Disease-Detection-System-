import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from .cnn_model import plant_disease_model

model = plant_disease_model()
model.load_state_dict(torch.load("plant_village_cnn.pth"))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

model.eval()

classes = {
    0 : "Paper bell bacterial spot",
    1: "Paper bell healthy",
    2: "Potato early blight",
    3: "Potato late blight",
    4: "Potato healthy",
    5: "Tomato bacterial spot",
    6: "Tomato early blight",
    7: "Tomato late blight",
    8: "Tomato leaf mold",
    9: "Tomato septoria leaf spot",
    10: "Tomato spider mites",
    11: "Tomato target spot",
    12: "Tomato yellow leaf curl virus",
    13: "Tomato mosaic virus",
    14: "Tomato healthy"
}



def predict_disease(image):
    img = Image.open(image)
    img = img.convert("RGB")
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        prediction = model(img)
        predicted_class = prediction.argmax(dim=1).item()

        probabilities = torch.softmax(prediction, dim=1)
        confidence = probabilities.max().item()

        final_prediction = classes[predicted_class]

        return final_prediction, confidence
