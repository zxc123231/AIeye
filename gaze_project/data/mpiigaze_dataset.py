import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from pathlib import Path
import sys
sys.path.append('/home/student313/gaze_project')
from configs.dataset_config import *

print("="*60)
print("ЗАГРУЗЧИК ДАННЫХ MPIIGAZE")
print("="*60)

class MPIIGazeDataset(Dataset):
    def __init__(self, split='train', images_per_participant=1500):
        self.base_path = BASE_PATH
        self.image_size = IMAGE_SIZE
        self.images = []
        self.gaze_labels = []
        
        print(f"\n Загрузка {split} данных...")
        
        # ВСЕ участники от p00 до p14
        all_participants = ['p00', 'p01', 'p02', 'p03', 'p04', 'p05', 
                           'p06', 'p07', 'p08', 'p09', 'p10', 'p11', 'p12', 'p13', 'p14']
        
        # 80% на train, 20% на test
        np.random.seed(42)
        np.random.shuffle(all_participants)
        split_idx = int(len(all_participants) * 0.8)
        
        if split == 'train':
            participants = all_participants[:split_idx]
        else:  # test
            participants = all_participants[split_idx:]
        
        print(f"   Участников: {len(participants)}")
        print(f"   Список: {participants}")
        
        for participant in participants:
            # Путь к аннотациям
            txt_path = self.base_path / "Annotation Subset" / f"{participant}.txt"
            # Путь к изображениям
            img_path = self.base_path / "Data" / "Original" / participant
            
            if not img_path.exists() or not txt_path.exists():
                print(f"    {participant}: данные не найдены")
                continue
            
            # Загружаем аннотации
            try:
                with open(txt_path, 'r') as f:
                    lines = f.readlines()
                
                gaze_data = []
                for line in lines[:images_per_participant]:
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        gaze = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
                        gaze_data.append(gaze)
                
                print(f"    {participant}: {len(gaze_data)} меток")
            except Exception as e:
                print(f"    {participant}: ошибка загрузки - {e}")
                continue
            
            # Собираем изображения
            day_folders = [d for d in img_path.iterdir() 
                          if d.is_dir() and d.name.startswith('day')]
            
            if not day_folders:
                continue
            
            image_counter = 0
            gaze_counter = 0
            
            for day_folder in sorted(day_folders):
                for img_file in sorted(day_folder.glob("*.jpg")):
                    if gaze_counter < len(gaze_data):
                        self.images.append(str(img_file))
                        self.gaze_labels.append(gaze_data[gaze_counter])
                        gaze_counter += 1
                        image_counter += 1
                        
                        if image_counter >= images_per_participant:
                            break
                if image_counter >= images_per_participant:
                    break
        
        print(f"\n    ВСЕГО: {len(self.images)} изображений, {len(self.gaze_labels)} меток")
    
     __len__(self):
        return len(self.images)
    
     __getitem__(self, idx):
        if len(self.images) == 0:
            img = np.zeros((*self.image_size, 3), dtype=np.uint8)
            img = img.astype(np.float32) / 255.0
            img = (img - MEAN) / STD
            img = img.transpose(2, 0, 1)
            gaze = np.zeros(3, dtype=np.float32)
            
            return {
                'image': torch.from_numpy(img).float(),
                'gaze': torch.from_numpy(gaze).float(),
                'path': 'dummy'
            }
        
        # Загрузка изображения
        img_path = self.images[idx]
        img = cv2.imread(img_path)
        
        if img is None:
            img = np.zeros((*self.image_size, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.image_size)
        
        # Нормализация
        img = img.astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        img = img.transpose(2, 0, 1)
        
        # Gaze вектор
        gaze = self.gaze_labels[idx].flatten().astype(np.float32)
        gaze_norm = np.linalg.norm(gaze)
        if gaze_norm > 0:
            gaze = gaze / gaze_norm
        
        return {
            'image': torch.from_numpy(img).float(),
            'gaze': torch.from_numpy(gaze).float(),
            'path': img_path
        }

def get_dataloaders(batch_size=32, images_per_participant=1500):
    """Создание загрузчиков данных (80% train, 20% test)"""
    
    print("\n" + "="*60)
    print(" СОЗДАНИЕ DATALOADER'ОВ")
    print("="*60)
    print("   Разделение: 80% train, 20% test")
    print(f"   Batch size: {batch_size}")
    print(f"   Изображений на участника: {images_per_participant}")
    
    train_dataset = MPIIGazeDataset('train', images_per_participant)
    test_dataset = MPIIGazeDataset('test', images_per_participant)
    
    # Дополнительно разделяем test на val и test (50/50)
    test_size = len(test_dataset)
    val_size = test_size // 2
    
    # Ручное разделение test датасета
    val_indices = list(range(val_size))
    test_indices = list(range(val_size, test_size))
    
    from torch.utils.data import Subset
    val_dataset = Subset(test_dataset, val_indices)
    test_dataset_final = Subset(test_dataset, test_indices)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset_final, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"\n ИТОГО:")
    print(f"    Train: {len(train_dataset)} изображений")
    print(f"    Val: {len(val_dataset)} изображений")
    print(f"    Test: {len(test_dataset_final)} изображений")
    print(f"    Батчей: train={len(train_loader)}, val={len(val_loader)}, test={len(test_loader)}")
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    # Тест
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=4, images_per_participant=10)
    
    for batch in train_loader:
        print(f"\n Тест батча:")
        print(f"   Изображения: {batch['image'].shape}")
        print(f"   Gaze: {batch['gaze'].shape}")
        print(f"   Пример gaze: {batch['gaze'][0].numpy()}")
        break