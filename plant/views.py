from django.shortcuts import render
from PIL  import Image
import torch
import torch.nn as nn
from torchvision import transforms

from .utils import predict_disease

# Create your views here.


def home(request):
    if request.method == "POST":
        image = request.FILES.get("image")

        if image:
            prediction, confidence = predict_disease(image)
        
            return render(request, "plant/home.html", {"prediction": prediction, "confidence": confidence})
    return render(request, "plant/home.html")

    