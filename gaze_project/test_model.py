import torch
import cv2
import numpy as np
from pathlib import Path
import sys
sys.path.append('/home/student313/gaze_project')

from configs.dataset_config import *
from models.gaze_model import GazeResNet

def test():
    # Загружаем модель
    model = GazeResNet('resnet18')
    model_path = MODELS_PATH / "best_model.pth"
    
    if model_path.exists():
        checkpoint = torch.load(model_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        print(f" Модель загружена: {model_path}")
        
        # Тест на первом изображении
        test_image = Path("/home/student313/Загрузки/MPIIGaze/Data/Original/p00/day01/0001.jpg")
        if test_image.exists():
            img = cv2.imread(str(test_image))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMAGE_SIZE)
            img = img.astype(np.float32) / 255.0
            img = (img - np.array(MEAN)) / np.array(STD)
            img = img.transpose(2, 0, 1)
            img_tensor = torch.from_numpy(img).float().unsqueeze(0)
            
            with torch.no_grad():
                output = model(img_tensor)
            
            gaze = output[0].numpy()
            print(f"\n Предсказанный вектор взгляда: {gaze}")
            print(f"   X: {gaze[0]:.4f}")
            print(f"   Y: {gaze[1]:.4f}")
            print(f"   Z: {gaze[2]:.4f}")
            
            # Конвертация в углы
            yaw = np.arctan2(gaze[0], gaze[2]) * 180 / np.pi
            pitch = np.arctan2(gaze[1], gaze[2]) * 180 / np.pi
            print(f"\nУглы:")
            print(f"   Yaw (горизонтальный): {yaw:.2f}°")
            print(f"   Pitch (вертикальный): {pitch:.2f}°")
        else:
            print(f" Изображение не найдено: {test_image}")
    else:
        print(f" Модель не найдена: {model_path}")
        print("   Сначала обучите модель: python train.py")

if __name__ == "__main__":
    test()