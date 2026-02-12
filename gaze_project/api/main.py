import torch
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pathlib import Path
import sys
import io
from PIL import Image
import uvicorn

sys.path.append('/home/student313/gaze_project')
from configs.dataset_config import *
from models.gaze_model import GazeResNet

app = FastAPI(title="Gaze Estimation API")

# Загрузка модели при старте
model = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

@app.on_event("startup")
def load_model():
    global model
    model = GazeResNet('resnet18')
    model_path = Path('/home/student313/gaze_project/models/best_model.pth')
    
    if model_path.exists():
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        print("Модель загружена успешно")
    else:
        print("Модель не найдена. Сначала обучите модель.")

class GazeResponse(BaseModel):
    gaze_x: float
    gaze_y: float
    gaze_z: float
    gaze_angle_horizontal: float
    gaze_angle_vertical: float

def preprocess_image(image_bytes):
    # Конвертация bytes в изображение
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMAGE_SIZE)
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    img = img.transpose(2, 0, 1)
    img_tensor = torch.from_numpy(img).float().unsqueeze(0)
    
    return img_tensor

def gaze_to_angles(gaze_vector):
    # Конвертация вектора взгляда в углы (в градусах)
    x, y, z = gaze_vector
    
    # Горизонтальный угол (yaw) - в плоскости XZ
    yaw = np.arctan2(x, z) * 180 / np.pi
    
    # Вертикальный угол (pitch) - в плоскости YZ
    pitch = np.arctan2(y, z) * 180 / np.pi
    
    return yaw, pitch

@app.get("/", response_class=HTMLResponse)
async def root():
    return """
    <html>
        <head>
            <title>Gaze Estimation API</title>
        </head>
        <body>
            <h1>Gaze Estimation API</h1>
            <p>Загрузите изображение для определения направления взгляда</p>
            <form action="/predict" method="post" enctype="multipart/form-data">
                <input type="file" name="file" accept="image/*">
                <input type="submit" value="Определить взгляд">
            </form>
        </body>
    </html>
    """

@app.post("/predict", response_model=GazeResponse)
async def predict(file: UploadFile = File(...)):
    try:
        # Чтение изображения
        contents = await file.read()
        
        # Предобработка
        img_tensor = preprocess_image(contents)
        img_tensor = img_tensor.to(device)
        
        # Предсказание
        with torch.no_grad():
            gaze_vector = model(img_tensor).cpu().numpy()[0]
        
        # Конвертация в углы
        yaw, pitch = gaze_to_angles(gaze_vector)
        
        return GazeResponse(
            gaze_x=float(gaze_vector[0]),
            gaze_y=float(gaze_vector[1]),
            gaze_z=float(gaze_vector[2]),
            gaze_angle_horizontal=float(yaw),
            gaze_angle_vertical=float(pitch)
        )
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)