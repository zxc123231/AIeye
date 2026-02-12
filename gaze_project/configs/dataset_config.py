from pathlib import Path

# Пути
BASE_PATH = Path("/home/student313/Загрузки/MPIIGaze")
PROJECT_PATH = Path("/home/student313/gaze_project")
MODELS_PATH = PROJECT_PATH / "models"
LOGS_PATH = PROJECT_PATH / "logs"

# Параметры изображений
IMAGE_SIZE = (224, 224)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Параметры обучения
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 50

# Создаем папки
MODELS_PATH.mkdir(exist_ok=True)
LOGS_PATH.mkdir(exist_ok=True)

print(f" Конфигурация загружена")
print(f" Данные: {BASE_PATH}")
print(f" Модели: {MODELS_PATH}")