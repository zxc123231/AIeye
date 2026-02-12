import sys
import torch
import cv2
import numpy as np
from pathlib import Path
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import json
from datetime import datetime

# Добавляем путь к проекту
import sys
sys.path.append('/home/student313/gaze_project')

from configs.dataset_config import *
from models.gaze_model import GazeResNet

class GazeEstimationApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = None
        self.current_image = None
        self.current_gaze = None
        self.image_path = None
        self.initUI()
        self.load_model()
    
    def initUI(self):
        self.setWindowTitle("Gaze Estimation - Определение направления взгляда")
        self.setGeometry(100, 100, 1400, 800)
        
        # Центральный виджет
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Главный горизонтальный layout
        main_layout = QHBoxLayout(central_widget)
        
        # ЛЕВАЯ ПАНЕЛЬ 
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_panel.setMaximumWidth(300)
        
        # Заголовок
        title_label = QLabel(" Gaze Estimation")
        title_label.setStyleSheet("font-size: 18px; font-weight: bold; padding: 10px;")
        title_label.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(title_label)
        
        # Группа загрузки
        load_group = QGroupBox("Загрузка изображения")
        load_layout = QVBoxLayout()
        
        self.btn_load = QPushButton(" Выбрать изображение")
        self.btn_load.clicked.connect(self.load_image)
        load_layout.addWidget(self.btn_load)
        
        self.btn_test = QPushButton(" Тестовое изображение")
        self.btn_test.clicked.connect(self.load_test_image)
        load_layout.addWidget(self.btn_test)
        
        load_group.setLayout(load_layout)
        left_layout.addWidget(load_group)
        
        # Информация о файле
        info_group = QGroupBox("Информация")
        info_layout = QVBoxLayout()
        
        self.file_label = QLabel("Файл: не выбран")
        self.file_label.setWordWrap(True)
        info_layout.addWidget(self.file_label)
        
        self.size_label = QLabel("Размер: -")
        info_layout.addWidget(self.size_label)
        
        info_group.setLayout(info_layout)
        left_layout.addWidget(info_group)
        
        # Результаты предсказания
        result_group = QGroupBox("Результаты")
        result_layout = QVBoxLayout()
        
        # Вектор взгляда
        vector_label = QLabel("Вектор взгляда:")
        vector_label.setStyleSheet("font-weight: bold;")
        result_layout.addWidget(vector_label)
        
        self.gaze_x_label = QLabel("X: -")
        self.gaze_y_label = QLabel("Y: -")
        self.gaze_z_label = QLabel("Z: -")
        result_layout.addWidget(self.gaze_x_label)
        result_layout.addWidget(self.gaze_y_label)
        result_layout.addWidget(self.gaze_z_label)
        
        result_layout.addWidget(QLabel(""))
        
        # Углы
        angles_label = QLabel("Углы (градусы):")
        angles_label.setStyleSheet("font-weight: bold;")
        result_layout.addWidget(angles_label)
        
        self.yaw_label = QLabel("Yaw (горизонт): -°")
        self.pitch_label = QLabel("Pitch (вертикаль): -°")
        result_layout.addWidget(self.yaw_label)
        result_layout.addWidget(self.pitch_label)
        
        result_group.setLayout(result_layout)
        left_layout.addWidget(result_group)
        
        # Кнопка предсказания
        self.btn_predict = QPushButton(" Определить взгляд")
        self.btn_predict.clicked.connect(self.predict_gaze)
        self.btn_predict.setEnabled(False)
        self.btn_predict.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-weight: bold;
                padding: 10px;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        left_layout.addWidget(self.btn_predict)
        
        # Кнопка сохранения
        self.btn_save = QPushButton(" Сохранить результат")
        self.btn_save.clicked.connect(self.save_result)
        self.btn_save.setEnabled(False)
        left_layout.addWidget(self.btn_save)
        
        left_layout.addStretch()
        
        # Статус бар
        self.status_label = QLabel(" Модель загружена" if self.model else "⏳ Загрузка модели...")
        self.status_label.setStyleSheet("color: blue; padding: 5px;")
        left_layout.addWidget(self.status_label)
        
        # ========== ЦЕНТРАЛЬНАЯ ПАНЕЛЬ ==========
        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        
        # Изображение
        image_group = QGroupBox("Изображение")
        image_layout = QVBoxLayout()
        
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(400, 400)
        self.image_label.setStyleSheet("border: 1px solid gray; background-color: #f0f0f0;")
        self.image_label.setText("Загрузите изображение")
        image_layout.addWidget(self.image_label)
        
        image_group.setLayout(image_layout)
        center_layout.addWidget(image_group)
        
        # ========== ПРАВАЯ ПАНЕЛЬ ==========
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        # Визуализация
        viz_group = QGroupBox("Визуализация взгляда")
        viz_layout = QVBoxLayout()
        
        self.figure = Figure(figsize=(5, 4), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        viz_layout.addWidget(self.canvas)
        
        viz_group.setLayout(viz_layout)
        right_layout.addWidget(viz_group)
        
        # Инструкция
        help_group = QGroupBox("Инструкция")
        help_layout = QVBoxLayout()
        
        help_text = QLabel(
            "1. Загрузите изображение с лицом\n"
            "2. Нажмите 'Определить взгляд'\n"
            "3. Просмотрите результаты\n"
            "4. Сохраните результат при необходимости\n\n"
            "Поддерживаемые форматы: JPG, PNG"
        )
        help_text.setStyleSheet("background-color: #f8f9fa; padding: 10px; border-radius: 5px;")
        help_layout.addWidget(help_text)
        
        help_group.setLayout(help_layout)
        right_layout.addWidget(help_group)
        
        # Добавляем все панели в главный layout
        main_layout.addWidget(left_panel)
        main_layout.addWidget(center_panel, 1)
        main_layout.addWidget(right_panel, 1)
    
    def load_model(self):
        """Загрузка обученной модели"""
        try:
            model_path = Path('/home/student313/gaze_project/models/best_model.pth')
            if model_path.exists():
                self.model = GazeResNet('resnet18')
                checkpoint = torch.load(model_path, map_location='cpu')
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model.eval()
                self.status_label.setText(" Модель загружена успешно")
                self.status_label.setStyleSheet("color: green; padding: 5px;")
            else:
                self.status_label.setText(" Модель не найдена. Обучите модель сначала.")
                self.status_label.setStyleSheet("color: orange; padding: 5px;")
        except Exception as e:
            self.status_label.setText(f" Ошибка загрузки модели: {str(e)[:50]}")
            self.status_label.setStyleSheet("color: red; padding: 5px;")
    
    def load_image(self):
        """Загрузка изображения из файла"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, 
            "Выберите изображение", 
            "/home/student313/Загрузки/MPIIGaze/Data/Original",
            "Images (*.jpg *.jpeg *.png *.bmp)"
        )
        
        if file_path:
            self.process_image(file_path)
    
    def load_test_image(self):
        """Загрузка тестового изображения из датасета"""
        test_path = Path("/home/student313/Загрузки/MPIIGaze/Data/Original/p00/day01/0001.jpg")
        if test_path.exists():
            self.process_image(str(test_path))
        else:
            QMessageBox.warning(self, "Ошибка", "Тестовое изображение не найдено")
    
    def process_image(self, file_path):
        """Обработка загруженного изображения"""
        self.image_path = file_path
        
        # Загружаем и отображаем изображение
        pixmap = QPixmap(file_path)
        if not pixmap.isNull():
            # Масштабируем для отображения
            scaled_pixmap = pixmap.scaled(400, 400, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.image_label.setPixmap(scaled_pixmap)
            
            # Обновляем информацию
            self.file_label.setText(f"Файл: {Path(file_path).name}")
            
            img = cv2.imread(file_path)
            if img is not None:
                h, w = img.shape[:2]
                self.size_label.setText(f"Размер: {w}x{h}")
            
            self.btn_predict.setEnabled(True)
            self.status_label.setText(" Изображение загружено")
            self.status_label.setStyleSheet("color: green; padding: 5px;")
    
    def predict_gaze(self):
        """Предсказание направления взгляда"""
        if self.model is None:
            QMessageBox.warning(self, "Ошибка", "Модель не загружена")
            return
        
        if self.image_path is None:
            QMessageBox.warning(self, "Ошибка", "Сначала загрузите изображение")
            return
        
        try:
            # Загружаем и обрабатываем изображение
            img = cv2.imread(self.image_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMAGE_SIZE)
            
            # Сохраняем для визуализации
            self.current_image = img.copy()
            
            # Нормализация
            img_normalized = img.astype(np.float32) / 255.0
            img_normalized = (img_normalized - MEAN) / STD
            img_normalized = img_normalized.transpose(2, 0, 1)
            
            # Тензор
            img_tensor = torch.from_numpy(img_normalized).float().unsqueeze(0)
            
            # Предсказание
            with torch.no_grad():
                gaze = self.model(img_tensor).numpy()[0]
            
            self.current_gaze = gaze
            
            # Обновляем UI
            self.update_results(gaze)
            self.visualize_gaze()
            
            self.btn_save.setEnabled(True)
            self.status_label.setText(" Предсказание выполнено")
            
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Ошибка предсказания: {str(e)}")
    
    def update_results(self, gaze):
        """Обновление отображения результатов"""
        self.gaze_x_label.setText(f"X: {gaze[0]:.4f}")
        self.gaze_y_label.setText(f"Y: {gaze[1]:.4f}")
        self.gaze_z_label.setText(f"Z: {gaze[2]:.4f}")
        
        # Вычисляем углы
        yaw = np.arctan2(gaze[0], gaze[2]) * 180 / np.pi
        pitch = np.arctan2(gaze[1], gaze[2]) * 180 / np.pi
        
        self.yaw_label.setText(f"Yaw (горизонт): {yaw:.2f}°")
        self.pitch_label.setText(f"Pitch (вертикаль): {pitch:.2f}°")
    
    def visualize_gaze(self):
        """Визуализация направления взгляда"""
        self.figure.clear()
        
        # Создаем 3 подграфика
        ax1 = self.figure.add_subplot(1, 3, 1)
        ax2 = self.figure.add_subplot(1, 3, 2)
        ax3 = self.figure.add_subplot(1, 3, 3, projection='3d')
        
        # 1. Исходное изображение
        ax1.imshow(self.current_image)
        ax1.set_title("Исходное")
        ax1.axis('off')
        
        # 2. Изображение с направлением взгляда
        ax2.imshow(self.current_image)
        h, w = self.current_image.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        # Масштабируем вектор для визуализации
        scale = 50
        dx = self.current_gaze[0] * scale
        dy = -self.current_gaze[1] * scale  # Y перевернут в изображении
        
        ax2.arrow(center_x, center_y, dx, dy, 
                 width=2, head_width=10, head_length=10,
                 fc='red', ec='red')
        ax2.plot(center_x, center_y, 'go', markersize=8)
        ax2.set_title("Направление взгляда")
        ax2.axis('off')
        
        # 3. 3D вектор
        ax3.quiver(0, 0, 0,
                  self.current_gaze[0],
                  self.current_gaze[1],
                  self.current_gaze[2],
                  color='red', arrow_length_ratio=0.1)
        
        ax3.set_xlim([-1, 1])
        ax3.set_ylim([-1, 1])
        ax3.set_zlim([-1, 1])
        ax3.set_xlabel('X')
        ax3.set_ylabel('Y')
        ax3.set_zlabel('Z')
        ax3.set_title('3D вектор')
        
        self.figure.tight_layout()
        self.canvas.draw()
    
    def save_result(self):
        """Сохранение результатов в файл"""
        if self.current_gaze is None:
            return
        
        # Создаем папку для результатов
        results_dir = Path('/home/student313/gaze_project/results')
        results_dir.mkdir(exist_ok=True)
        
        # Сохраняем JSON с результатами
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        result_data = {
            'timestamp': str(datetime.now()),
            'image': str(self.image_path),
            'gaze_vector': self.current_gaze.tolist(),
            'gaze_x': float(self.current_gaze[0]),
            'gaze_y': float(self.current_gaze[1]),
            'gaze_z': float(self.current_gaze[2]),
            'yaw': float(np.arctan2(self.current_gaze[0], self.current_gaze[2]) * 180 / np.pi),
            'pitch': float(np.arctan2(self.current_gaze[1], self.current_gaze[2]) * 180 / np.pi)
        }
        
        json_path = results_dir / f'result_{timestamp}.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)
        
        # Сохраняем визуализацию
        viz_path = results_dir / f'visualization_{timestamp}.png'
        self.figure.savefig(viz_path, dpi=150, bbox_inches='tight')
        
        QMessageBox.information(
            self, 
            "Сохранено", 
            f"Результаты сохранены:\n"
            f" JSON: {json_path.name}\n"
            f"  Визуализация: {viz_path.name}"
        )

def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    # Темная тема
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.WindowText, Qt.white)
    palette.setColor(QPalette.Base, QColor(25, 25, 25))
    palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ToolTipBase, Qt.white)
    palette.setColor(QPalette.ToolTipText, Qt.white)
    palette.setColor(QPalette.Text, Qt.white)
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, Qt.white)
    palette.setColor(QPalette.BrightText, Qt.red)
    palette.setColor(QPalette.Highlight, QColor(142, 45, 197).lighter())
    palette.setColor(QPalette.HighlightedText, Qt.black)
    app.setPalette(palette)
    
    window = GazeEstimationApp()
    window.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()