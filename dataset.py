"""
Dataset utilities for Quick Draw classification.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split


class QuickDrawDataset(Dataset):
    """PyTorch Dataset for Quick Draw data."""
    
    def __init__(self, images, labels=None):
        """
        Initialize the dataset.
        
        Args:
            images (np.ndarray): Image data of shape (n_samples, 784)
            labels (np.ndarray): Labels of shape (n_samples,) or None for test set
        """
        self.images = torch.FloatTensor(images)
        self.labels = torch.LongTensor(labels) if labels is not None else None
        self.has_labels = labels is not None
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        
        if self.has_labels:
            label = self.labels[idx]
            return image, label
        else:
            return image


def load_data(data_dir='processed_data', preprocessed=True):
    """
    Load Quick Draw data from .npz files.
    
    Args:
        data_dir (str): Directory containing the data files
        preprocessed (bool): Whether to load preprocessed or raw data
    
    Returns:
        tuple: (X_train, y_train, X_test, class_names)
    """
    import os
    
    if preprocessed:
        train_file = os.path.join(data_dir, 'quickdraw_train_preprocessed.npz')
        test_file = os.path.join(data_dir, 'quickdraw_test_preprocessed.npz')
    else:
        train_file = os.path.join(data_dir, 'quickdraw_train.npz')
        test_file = os.path.join(data_dir, 'quickdraw_test.npz')
    
    # Load training data
    train_data = np.load(train_file)
    X_train = train_data['x_train']
    y_train = train_data['y_train']
    class_names = train_data['class_names']
    
    # Load test data
    test_data = np.load(test_file)
    X_test = test_data['test_images']
    
    print(f"Loaded data from {data_dir} ({'preprocessed' if preprocessed else 'raw'})")
    print(f"  Training: {X_train.shape}, Labels: {y_train.shape}")
    print(f"  Test: {X_test.shape}")
    print(f"  Classes ({len(class_names)}): {', '.join(class_names)}")
    
    return X_train, y_train, X_test, class_names


def create_data_loaders(X_train, y_train, X_test, 
                       batch_size=64, 
                       val_split=0.2, 
                       random_seed=42):
    """
    Create PyTorch DataLoaders for training, validation, and test sets.
    
    Args:
        X_train (np.ndarray): Training images
        y_train (np.ndarray): Training labels
        X_test (np.ndarray): Test images
        batch_size (int): Batch size for data loaders
        val_split (float): Fraction of training data to use for validation
        random_seed (int): Random seed for reproducibility
    
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    # Create full training dataset
    full_train_dataset = QuickDrawDataset(X_train, y_train)
    
    # Split into train and validation
    val_size = int(len(full_train_dataset) * val_split)
    train_size = len(full_train_dataset) - val_size
    
    generator = torch.Generator().manual_seed(random_seed)
    train_dataset, val_dataset = random_split(
        full_train_dataset, 
        [train_size, val_size],
        generator=generator
    )
    
    # Create test dataset (no labels for actual test set)
    test_dataset = QuickDrawDataset(X_test, labels=None)
    
    # Create data loaders optimized for GPU
    use_cuda = torch.cuda.is_available()
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=use_cuda,
        persistent_workers=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
        persistent_workers=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
        persistent_workers=False
    )
    
    print(f"\nDataLoaders created:")
    print(f"  Train: {len(train_dataset)} samples ({len(train_loader)} batches)")
    print(f"  Val:   {len(val_dataset)} samples ({len(val_loader)} batches)")
    print(f"  Test:  {len(test_dataset)} samples ({len(test_loader)} batches)")
    print(f"  Batch size: {batch_size}")
    
    return train_loader, val_loader, test_loader


def get_class_distribution(y_train, class_names):
    """
    Get the distribution of classes in the training data.
    
    Args:
        y_train (np.ndarray or torch.Tensor): Training labels
        class_names (np.ndarray): Array of class names
    
    Returns:
        dict: Dictionary mapping class names to counts
    """
    if isinstance(y_train, torch.Tensor):
        y_train = y_train.numpy()
    
    unique, counts = np.unique(y_train, return_counts=True)
    distribution = {class_names[i]: count for i, count in zip(unique, counts)}
    return distribution


if __name__ == '__main__':
    # Test dataset creation
    print("=" * 70)
    print("TESTING DATASET MODULE")
    print("=" * 70)
    
    # Load data
    X_train, y_train, X_test, class_names = load_data()
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        X_train, y_train, X_test,
        batch_size=64,
        val_split=0.2
    )
    
    # Test a batch
    print("\n" + "=" * 70)
    print("TESTING BATCH LOADING")
    print("=" * 70)
    
    for images, labels in train_loader:
        print(f"Batch images shape: {images.shape}")
        print(f"Batch labels shape: {labels.shape}")
        print(f"Image dtype: {images.dtype}")
        print(f"Label dtype: {labels.dtype}")
        print(f"Sample label values: {labels[:5]}")
        break
    
    # Display class distribution
    print("\n" + "=" * 70)
    print("CLASS DISTRIBUTION")
    print("=" * 70)
    distribution = get_class_distribution(y_train, class_names)
    for class_name, count in distribution.items():
        print(f"  {class_name:15s}: {count:5d} samples")
