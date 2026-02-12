import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
import sys
sys.path.append('/home/student313/gaze_project')

from configs.dataset_config import *
from data.mpiigaze_dataset import get_dataloaders
from models.gaze_model import GazeResNet

class Trainer:
    def __init__(self, model_name='resnet18', batch_size=32, lr=0.001):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\n Устройство: {self.device}")
        
        # Загружаем данные (80/20)
        self.train_loader, self.val_loader, self.test_loader = get_dataloaders(
            batch_size=batch_size, 
            images_per_participant=1000  # Увеличить до 500+ для полного обучения
        )
        
        # Модель
        self.model = GazeResNet(model_name).to(self.device)
        
        # Оптимизация
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=3
        )
        
        self.best_val_loss = float('inf')
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        
        for batch in self.train_loader:
            images = batch['image'].to(self.device)
            gaze = batch['gaze'].to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, gaze)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(self.train_loader)
    
    def validate(self, loader):
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in loader:
                images = batch['image'].to(self.device)
                gaze = batch['gaze'].to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, gaze)
                total_loss += loss.item()
        
        return total_loss / len(loader)
    
    def train(self, epochs=20):
        print("\n" + "="*60)
        print(" НАЧАЛО ОБУЧЕНИЯ")
        print("="*60)
        print(f" Эпох: {epochs}")
        print(f" LR: {self.optimizer.param_groups[0]['lr']}")
        print("="*60)
        
        for epoch in range(epochs):
            # Обучение
            train_loss = self.train_epoch()
            
            # Валидация
            val_loss = self.validate(self.val_loader)
            
            # Scheduler
            self.scheduler.step(val_loss)
            
            # Сохраняем лучшую модель
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_model('best_model.pth')
                print(f" Эпоха {epoch+1}: val_loss улучшился до {val_loss:.6f}")
            
            # Вывод каждые 5 эпох
            if (epoch + 1) % 5 == 0:
                print(f"\n Эпоха {epoch+1}/{epochs}")
                print(f"   Train Loss: {train_loss:.6f}")
                print(f"   Val Loss: {val_loss:.6f}")
                print(f"   LR: {self.optimizer.param_groups[0]['lr']:.6f}")
                print(f"   Best Val Loss: {self.best_val_loss:.6f}")
        
        # Финальное тестирование
        test_loss = self.validate(self.test_loader)
        
        print("\n" + "="*60)
        print(" ОБУЧЕНИЕ ЗАВЕРШЕНО")
        print("="*60)
        print(f" Лучший Val Loss: {self.best_val_loss:.6f}")
        print(f" Финальный Test Loss: {test_loss:.6f}")
        
        # Рекомендация
        if self.best_val_loss < 0.1:
            print(" Модель ГОТОВА к использованию!")
        else:
            print(" Модель можно дообучить. Увеличьте эпохи или данные.")
    
    def save_model(self, filename):
        save_path = MODELS_PATH / filename
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss
        }, save_path)

def main():
    # Параметры обучения
    trainer = Trainer(
        model_name='resnet18',
        batch_size=32,
        lr=0.001
    )
    
    # Запуск обучения (20 эпох достаточно)
    trainer.train(epochs=20)

if __name__ == "__main__":
    main()