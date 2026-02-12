MPIIGaze - Определение направления взгляда

СТРУКТУРА ПРОЕКТА
gaze_project/
configs/dataset_config.py # Конфигурация путей и параметров

data/mpiigaze_dataset.py # Загрузка данных и аннотаций

models/gaze_model.py # Архитектура нейросети

api/main.py # FastAPI endpoints

test_api.py # Тестовый API (без модели)

train.py # Обучение модели

test_model.py # Тестирование модели

visualize.py # Визуализация результатов

requirements.txt # Зависимости

ЗАПУСК ПРОЕКТА

cd /home/student313/gaze_project


Процесс обучения:

  Загружает изображения и аннотации из папки Annotation Subset

  Обучает модель ResNet18 в течение 30 эпох

  Сохраняет лучшую модель в models/best_model.pth
 
  Выводит график ошибок на обучении и валидации


ЗАПУСК ОБУЕНИЯ ТЕСТ 

python train.py --epochs 5

ЗАПУСК ПОЛНОГО ОБУЧЕНИЯ 

python train.py --epochs 20 --batch_size 32 --lr 0.001

ПРОВЕРКА КАЧЕСТВА МОДЕЛИ 

python test_model.py

ЗАПУСК ГРАФИЧЕСКОГО ОКРУЖЕНИЯ

python gui_app.py

ЗАПУСТИТЬ API

python run_api.py

РАБОТА С ПРИЛОЖЕНИЕМ

запуск

conda activate cl3ks
cd /home/student313/gaze_project
python gui_app.py