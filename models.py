"""
MLP Model Architectures for Quick Draw Classification
Contains two architectures:
- PancakeMLP (Part A): Shallow but wide network
- TowerMLP (Part B): Deep but narrow network
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PancakeMLP(nn.Module):
    """
    Part A: The Pancake (Width Focus)
    Shallow but wide network focusing on raw memorization power.
    
    Architecture:
    - Hidden Layers: 2
    - Neurons per layer: 1536, 1024
    - Activation: GELU
    - Regularization: Batch Normalization + Dropout
    """
    
    def __init__(self, input_size=784, num_classes=15, dropout_rate=0.4):
        super(PancakeMLP, self).__init__()
        
        # Layer 1: Input -> 1536 neurons
        self.fc1 = nn.Linear(input_size, 1536)
        self.bn1 = nn.BatchNorm1d(1536)
        self.dropout1 = nn.Dropout(dropout_rate)

        # Layer 2: 1536 -> 1024 neurons
        self.fc2 = nn.Linear(1536, 1024)
        self.bn2 = nn.BatchNorm1d(1024)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # Output Layer: 1024 -> num_classes
        self.fc_out = nn.Linear(1024, num_classes)
        
        # Initialize weights using He initialization (good for GELU)
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using He initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 784) or (batch_size, 28, 28)
        
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        # Flatten the input if needed
        x = x.view(-1, 784)
        
        # Layer 1: Linear -> BatchNorm -> GELU -> Dropout
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.gelu(x)
        x = self.dropout1(x)
        
        # Layer 2: Linear -> BatchNorm -> GELU -> Dropout
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.gelu(x)
        x = self.dropout2(x)
        
        # Output Layer: Linear (no activation, return logits)
        x = self.fc_out(x)
        
        return x
    
    def get_num_parameters(self):
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TowerMLP(nn.Module):
    """
    Part B: The Tower (Depth Focus)
    Deep but narrow network focusing on hierarchical feature learning.
    
    Architecture:
    - Hidden Layers: 5
    - Neurons per layer: 512, 256, 128, 128, 64, 32
    - Activation: GELU
    - Regularization: Batch Normalization + Dropout
    - Strategy: Gradual decrease to help with vanishing gradients
    """
    
    def __init__(self, input_size=784, num_classes=15, dropout_rate=0.4):
        super(TowerMLP, self).__init__()
        
        # Layer 1: Input -> 512 neurons
        self.fc1 = nn.Linear(input_size, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        # Layer 2: 512 -> 256 neurons
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # Layer 3: 256 -> 128 neurons
        self.fc3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.dropout3 = nn.Dropout(dropout_rate)
        
        # Layer 4: 128 -> 128 neurons
        self.fc4 = nn.Linear(128, 128)
        self.bn4 = nn.BatchNorm1d(128)
        self.dropout4 = nn.Dropout(dropout_rate)
        
        # Layer 5: 128 -> 64 neurons
        self.fc5 = nn.Linear(128, 64)
        self.bn5 = nn.BatchNorm1d(64)
        self.dropout5 = nn.Dropout(dropout_rate)

        # Layer 6: 64 -> 32 neurons
        self.fc6 = nn.Linear(64, 32)
        self.bn6 = nn.BatchNorm1d(32)
        self.dropout6 = nn.Dropout(dropout_rate)
        
        # Output Layer: 32 -> num_classes
        self.fc_out = nn.Linear(32, num_classes)
        
        # Initialize weights using He initialization
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using He initialization for better gradient flow."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass through the deep network.
        
        Args:
            x: Input tensor of shape (batch_size, 784) or (batch_size, 28, 28)
        
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        # Flatten the input if needed
        x = x.view(-1, 784)
        
        # Layer 1: Linear -> BatchNorm -> GELU -> Dropout
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.gelu(x)
        x = self.dropout1(x)
        
        # Layer 2: Linear -> BatchNorm -> GELU -> Dropout
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.gelu(x)
        x = self.dropout2(x)
        
        # Layer 3: Linear -> BatchNorm -> GELU -> Dropout
        x = self.fc3(x)
        x = self.bn3(x)
        x = F.gelu(x)
        x = self.dropout3(x)
        
        # Layer 4: Linear -> BatchNorm -> GELU -> Dropout
        x = self.fc4(x)
        x = self.bn4(x)
        x = F.gelu(x)
        x = self.dropout4(x)
        
        # Layer 5: Linear -> BatchNorm -> GELU -> Dropout
        x = self.fc5(x)
        x = self.bn5(x)
        x = F.gelu(x)
        x = self.dropout5(x)
        
        # Layer 6: Linear -> BatchNorm -> GELU -> Dropout
        x = self.fc6(x)
        x = self.bn6(x)
        x = F.gelu(x)
        x = self.dropout6(x)
        
        # Output Layer: Linear (no activation, return logits)
        x = self.fc_out(x)
        
        return x
    
    def get_num_parameters(self):
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class BaselineMLP(nn.Module):
    """
    Baseline MLP for comparison.
    Simple 2-layer architecture as provided in the assignment.
    """
    
    def __init__(self, input_size=784, num_classes=15):
        super(BaselineMLP, self).__init__()
        # First Hidden Layer: 512 neurons
        self.fc1 = nn.Linear(input_size, 512)
        # Output Layer: Maps to num_classes
        self.fc2 = nn.Linear(512, num_classes)
    
    def forward(self, x):
        # 1. Flatten the image
        x = x.view(-1, 784)
        
        # 2. Pass through first layer + Activation
        x = self.fc1(x)
        x = F.relu(x)  # Rectified Linear Unit
        
        # 3. Output layer (Raw logits)
        x = self.fc2(x)
        return x
    
    def get_num_parameters(self):
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def get_model(model_name='baseline', input_size=784, num_classes=15, **kwargs):
    """
    Factory function to create models.
    
    Args:
        model_name (str): Name of the model ('baseline', 'pancake', 'tower')
        input_size (int): Input dimension
        num_classes (int): Number of output classes
        **kwargs: Additional arguments for specific models (e.g., dropout_rate)
    
    Returns:
        nn.Module: The requested model
    """
    model_name = model_name.lower()
    
    if model_name == 'baseline':
        return BaselineMLP(input_size, num_classes)
    elif model_name == 'pancake':
        dropout_rate = kwargs.get('dropout_rate', 0.3)
        return PancakeMLP(input_size, num_classes, dropout_rate)
    elif model_name == 'tower':
        dropout_rate = kwargs.get('dropout_rate', 0.2)
        return TowerMLP(input_size, num_classes, dropout_rate)
    else:
        raise ValueError(f"Unknown model: {model_name}. Choose from 'baseline', 'pancake', 'tower'")


if __name__ == '__main__':
    # Test model creation and display architecture
    print("=" * 70)
    print("MODEL ARCHITECTURES COMPARISON")
    print("=" * 70)
    
    models = {
        'Baseline MLP': BaselineMLP(),
        'Pancake MLP (Wide)': PancakeMLP(),
        'Tower MLP (Deep)': TowerMLP()
    }
    
    for name, model in models.items():
        print(f"\n{name}")
        print("-" * 70)
        print(model)
        print(f"\nTotal Parameters: {model.get_num_parameters():,}")
        
        # Test forward pass
        dummy_input = torch.randn(32, 784)
        output = model(dummy_input)
        print(f"Input shape: {dummy_input.shape}")
        print(f"Output shape: {output.shape}")
