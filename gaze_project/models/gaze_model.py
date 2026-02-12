import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class GazeResNet(nn.Module):
    def __init__(self, backbone='resnet18'):
        super(GazeResNet, self).__init__()
        
        if backbone == 'resnet18':
            self.backbone = models.resnet18(pretrained=True)
            feature_dim = 512
        else:
            self.backbone = models.resnet34(pretrained=True)
            feature_dim = 512
        
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        self.regression_head = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 3)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        gaze = self.regression_head(features)
        
        gaze_norm = torch.norm(gaze, dim=1, keepdim=True)
        gaze = gaze / (gaze_norm + 1e-8)
        
        return gaze

class GazeCNN(nn.Module):
    def __init__(self):
        super(GazeCNN, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2)
        
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)
        
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2)
        
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2)
        
        self.fc1 = nn.Linear(256 * 14 * 14, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 3)
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        
        gaze_norm = torch.norm(x, dim=1, keepdim=True)
        x = x / (gaze_norm + 1e-8)
        
        return x

def create_model(model_name='resnet18'):
    if model_name == 'cnn':
        model = GazeCNN()
    else:
        model = GazeResNet(model_name)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Модель: {model_name}")
    print(f"Параметров: {total_params:,}")
    
    return model