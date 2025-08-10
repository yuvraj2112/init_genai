from fastapi import FastAPI, UploadFile, File
from model import predict
import shutil
from pathlib import Path

app = FastAPI()

TMP_DIR = Path("tmp")
TMP_DIR.mkdir(exist_ok=True)

@app.post("/predict")
async def classify(file: UploadFile = File(...)):
  print("temp_path", TMP_DIR)
  temp_path = f"./{TMP_DIR}/{file.filename}"
  print("temp_path", temp_path)
  with open(temp_path, "wb") as buffer:
    shutil.copyfileobj(file.file, buffer)

  result = predict(temp_path)
  return {"prediction": result}