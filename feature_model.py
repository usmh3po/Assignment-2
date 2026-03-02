"""
MLP models for feature-based classification.
Same architecture as Pancake and Tower but adapted for features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PancakeFeatureMLP(nn.Module):
    """
    Pancake architecture for features (2 layers, wide).
    """
    
    def __init__(self, input_size, num_classes=15, dropout_rate=0.3):
        super(PancakeFeatureMLP, self).__init__()
        
        self.fc1 = nn.Linear(input_size, 1024)
        self.bn1 = nn.BatchNorm1d(1024)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.fc2 = nn.Linear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        self.fc_out = nn.Linear(512, num_classes)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.gelu(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.gelu(x)
        x = self.dropout2(x)
        
        x = self.fc_out(x)
        return x
    
    def get_num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TowerFeatureMLP(nn.Module):
    """
    Tower architecture for features (6 layers, narrow).
    """
    
    def __init__(self, input_size, num_classes=15, dropout_rate=0.2):
        super(TowerFeatureMLP, self).__init__()
        
        self.fc1 = nn.Linear(input_size, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.fc2 = nn.Linear(256, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        self.fc3 = nn.Linear(256, 256)
        self.bn3 = nn.BatchNorm1d(256)
        self.dropout3 = nn.Dropout(dropout_rate)
        
        self.fc4 = nn.Linear(256, 256)
        self.bn4 = nn.BatchNorm1d(256)
        self.dropout4 = nn.Dropout(dropout_rate)
        
        self.fc5 = nn.Linear(256, 256)
        self.bn5 = nn.BatchNorm1d(256)
        self.dropout5 = nn.Dropout(dropout_rate)
        
        self.fc6 = nn.Linear(256, 128)
        self.bn6 = nn.BatchNorm1d(128)
        self.dropout6 = nn.Dropout(dropout_rate)
        
        self.fc_out = nn.Linear(128, num_classes)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.gelu(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.gelu(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        x = self.bn3(x)
        x = F.gelu(x)
        x = self.dropout3(x)
        
        x = self.fc4(x)
        x = self.bn4(x)
        x = F.gelu(x)
        x = self.dropout4(x)
        
        x = self.fc5(x)
        x = self.bn5(x)
        x = F.gelu(x)
        x = self.dropout5(x)
        
        x = self.fc6(x)
        x = self.bn6(x)
        x = F.gelu(x)
        x = self.dropout6(x)
        
        x = self.fc_out(x)
        return x
    
    def get_num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == '__main__':
    pancake = PancakeFeatureMLP(input_size=49, num_classes=15)
    tower = TowerFeatureMLP(input_size=49, num_classes=15)
    
    print(f"Pancake Feature MLP: {pancake.get_num_parameters():,} parameters")
    print(f"Tower Feature MLP: {tower.get_num_parameters():,} parameters")
    
    dummy = torch.randn(32, 49)
    out1 = pancake(dummy)
    out2 = tower(dummy)
    print(f"\nInput: {dummy.shape}")
    print(f"Output: {out1.shape}")
