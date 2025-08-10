# https://medium.com/decodingml/ml-serving-101-core-architectures-cf8cbb852aa8

import torch
from torchvision import models, transforms
from PIL import Image
import requests

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.eval()

transform = transforms.Compose([
  transforms.Resize((224, 224)),
  transforms.ToTensor(),
  transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
  )
])

LABELS_URL="https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
response = requests.get(LABELS_URL)
labels = [line.strip() for line in response.text.splitlines()]

def predict(img_path):
  image = Image.open(img_path).convert("RGB")
  input_tensor = transform(image).unsqueeze(0)

  with torch.no_grad():
    output = model(input_tensor)
  probs = torch.nn.functional.softmax(output[0], dim=0)
  top_p, top_i = torch.topk(probs, 5)
  top_labels = [(labels[idx], round(prob.item(), 4)) for idx, prob in zip(top_i, top_p)]
  return top_labels