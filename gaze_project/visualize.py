import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
sys.path.append('/home/student313/gaze_project')

from configs.dataset_config import *
from models.gaze_model import GazeResNet

def draw_gaze_on_image(image_path, gaze_vector, save_path=None):
    # Загрузка изображения
    img = cv2.imread(str(image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    height, width = img.shape[:2]
    
    # Центр изображения
    center_x = width // 2
    center_y = height // 2
    
    # Масштабирование вектора взгляда для визуализации
    scale = 100
    end_x = int(center_x + gaze_vector[0] * scale)
    end_y = int(center_y - gaze_vector[1] * scale)  # минус потому что Y вниз
    
    # Создание фигуры
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 1. Исходное изображение
    axes[0].imshow(img)
    axes[0].set_title("Исходное изображение")
    axes[0].axis('off')
    
    # 2. Изображение с направлением взгляда
    axes[1].imshow(img)
    axes[1].arrow(center_x, center_y, 
                  gaze_vector[0] * scale, -gaze_vector[1] * scale,
                  width=3, head_width=10, head_length=10, 
                  fc='red', ec='red')
    axes[1].plot(center_x, center_y, 'go', markersize=10)
    axes[1].set_title("Направление взгляда")
    axes[1].axis('off')
    
    # 3. 3D визуализация вектора
    ax = fig.add_subplot(1, 3, 3, projection='3d')
    ax.quiver(0, 0, 0, 
              gaze_vector[0], gaze_vector[1], gaze_vector[2],
              color='red', arrow_length_ratio=0.1)
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title("3D вектор взгляда")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Визуализация сохранена: {save_path}")
    
    plt.show()

def test_visualization():
    # Загрузка модели
    model = GazeResNet('resnet18')
    model_path = Path('/home/student313/gaze_project/models/best_model.pth')
    
    if model_path.exists():
        checkpoint = torch.load(model_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        # Тестовое изображение
        test_image = Path("/home/student313/Загрузки/MPIIGaze/Data/Original/p00/day01/0001.jpg")
        
        if test_image.exists():
            # Предобработка
            img = cv2.imread(str(test_image))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img, IMAGE_SIZE)
            img_normalized = img_resized.astype(np.float32) / 255.0
            img_normalized = (img_normalized - MEAN) / STD
            img_tensor = torch.from_numpy(img_normalized).permute(2, 0, 1).float().unsqueeze(0)
            
            # Предсказание
            with torch.no_grad():
                gaze = model(img_tensor).numpy()[0]
            
            print(f"Вектор взгляда: {gaze}")
            
            # Визуализация
            draw_gaze_on_image(test_image, gaze, 'gaze_visualization.png')
    else:
        print("Модель не найдена. Сначала обучите модель.")

if __name__ == "__main__":
    test_visualization()