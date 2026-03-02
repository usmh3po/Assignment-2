"""
Training and evaluation utilities for MLP models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import time
import os
import json


class Trainer:
    """Trainer class for MLP models."""
    
    def __init__(self, model, device='cuda', learning_rate=0.001, l1_lambda=0.0):
        """
        Initialize the trainer.
        
        Args:
            model (nn.Module): The model to train
            device (str): Device to use ('cuda' or 'cpu')
            learning_rate (float): Learning rate for optimizer
            l1_lambda (float): L1 regularization strength
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.learning_rate = learning_rate
        self.l1_lambda = l1_lambda
        
        self.criterion = nn.CrossEntropyLoss()
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )
        
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=2
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'epoch_times': [],
            'learning_rates': []
        }
        
        print(f"Trainer initialized on device: {self.device}")
        print(f"Model parameters: {model.get_num_parameters():,}")
    
    def train_epoch(self, train_loader):
        """
        Train for one epoch.
        
        Args:
            train_loader (DataLoader): Training data loader
        
        Returns:
            tuple: (average_loss, accuracy)
        """
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        progress_bar = tqdm(train_loader, desc='Training', leave=False)
        
        for images, labels in progress_bar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Add L1 regularization
            if self.l1_lambda > 0:
                l1_norm = sum(p.abs().sum() for p in self.model.parameters())
                loss = loss + self.l1_lambda * l1_norm
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            total_loss += loss.item()
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def validate(self, val_loader):
        """
        Validate the model.
        
        Args:
            val_loader (DataLoader): Validation data loader
        
        Returns:
            tuple: (average_loss, accuracy)
        """
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            progress_bar = tqdm(val_loader, desc='Validation', leave=False)
            
            for images, labels in progress_bar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Calculate accuracy
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                total_loss += loss.item()
                
                # Update progress bar
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100. * correct / total:.2f}%'
                })
        
        avg_loss = total_loss / len(val_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def train(self, train_loader, val_loader, epochs=50, early_stopping_patience=15, 
              early_stop_on='loss'):
        """
        Train the model for multiple epochs.
        
        Args:
            train_loader (DataLoader): Training data loader
            val_loader (DataLoader): Validation data loader
            epochs (int): Number of epochs to train
            early_stopping_patience (int): Patience for early stopping
            early_stop_on (str): 'loss' or 'acc' for early stopping criterion
        
        Returns:
            dict: Training history
        """
        if early_stop_on == 'loss':
            best_val_metric = float('inf')
        else:
            best_val_metric = 0
        patience_counter = 0
        
        print(f"\nStarting training for {epochs} epochs...")
        print(f"Early stopping patience: {early_stopping_patience}")
        print("=" * 70)
        
        for epoch in range(epochs):
            epoch_start_time = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_acc = self.validate(val_loader)
            
            # Update learning rate based on validation loss
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Record epoch time
            epoch_time = time.time() - epoch_start_time
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['epoch_times'].append(epoch_time)
            self.history['learning_rates'].append(current_lr)
            
            # Print epoch summary
            print(f"Epoch [{epoch+1:3d}/{epochs}] | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
                  f"Time: {epoch_time:.2f}s | LR: {current_lr:.6f}")
            
            # Early stopping
            if early_stop_on == 'loss':
                if val_loss < best_val_metric:
                    best_val_metric = val_loss
                    patience_counter = 0
                    self.save_checkpoint('best_model.pth', epoch, val_acc)
                else:
                    patience_counter += 1
            else:
                if val_acc > best_val_metric:
                    best_val_metric = val_acc
                    patience_counter = 0
                    self.save_checkpoint('best_model.pth', epoch, val_acc)
                else:
                    patience_counter += 1
            
            if patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                if early_stop_on == 'loss':
                    print(f"Best validation loss: {best_val_metric:.4f}")
                else:
                    print(f"Best validation accuracy: {best_val_metric:.2f}%")
                break
        
        print("=" * 70)
        print(f"Training completed!")
        
        return self.history
    
    def predict(self, test_loader):
        """
        Make predictions on test data.
        
        Args:
            test_loader (DataLoader): Test data loader
        
        Returns:
            np.ndarray: Predictions
        """
        self.model.eval()
        all_predictions = []
        
        with torch.no_grad():
            progress_bar = tqdm(test_loader, desc='Predicting')
            
            for batch in progress_bar:
                if isinstance(batch, tuple):
                    images, _ = batch
                else:
                    images = batch
                
                images = images.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs.data, 1)
                all_predictions.extend(predicted.cpu().numpy())
        
        return np.array(all_predictions)
    
    def save_checkpoint(self, filepath, epoch, val_acc):
        """
        Save model checkpoint.
        
        Args:
            filepath (str): Path to save the checkpoint
            epoch (int): Current epoch
            val_acc (float): Validation accuracy
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_acc': val_acc,
            'history': self.history
        }
        torch.save(checkpoint, filepath)
    
    def load_checkpoint(self, filepath):
        """
        Load model checkpoint.
        
        Args:
            filepath (str): Path to the checkpoint
        
        Returns:
            dict: Checkpoint dictionary
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']
        
        print(f"Loaded checkpoint from {filepath}")
        print(f"Epoch: {checkpoint['epoch']}, Val Acc: {checkpoint['val_acc']:.2f}%")
        
        return checkpoint
    
    def save_history(self, filepath):
        """
        Save training history to JSON file.
        
        Args:
            filepath (str): Path to save the history
        """
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"Training history saved to {filepath}")


def evaluate_model(model, data_loader, device='cuda'):
    """
    Evaluate a model on a dataset with labels.
    
    Args:
        model (nn.Module): The model to evaluate
        data_loader (DataLoader): Data loader with labels
        device (str): Device to use
    
    Returns:
        tuple: (accuracy, loss)
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    criterion = nn.CrossEntropyLoss()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc='Evaluating'):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            total_loss += loss.item()
    
    accuracy = 100. * correct / total
    avg_loss = total_loss / len(data_loader)
    
    return accuracy, avg_loss


if __name__ == '__main__':
    # Test trainer with a simple model
    from models import BaselineMLP
    from dataset import load_data, create_data_loaders
    
    print("=" * 70)
    print("TESTING TRAINER MODULE")
    print("=" * 70)
    
    # Load data
    X_train, y_train, X_test, class_names = load_data()
    
    # Create data loaders with smaller batch for testing
    train_loader, val_loader, test_loader = create_data_loaders(
        X_train, y_train, X_test,
        batch_size=128,
        val_split=0.2
    )
    
    # Create model
    model = BaselineMLP(input_size=784, num_classes=15)
    
    # Create trainer
    trainer = Trainer(model, learning_rate=0.001)
    
    # Train for 2 epochs as a test
    print("\nRunning quick test training (2 epochs)...")
    history = trainer.train(train_loader, val_loader, epochs=2, early_stopping_patience=10)
    
    print("\nTraining history:")
    print(f"  Final train accuracy: {history['train_acc'][-1]:.2f}%")
    print(f"  Final val accuracy: {history['val_acc'][-1]:.2f}%")
