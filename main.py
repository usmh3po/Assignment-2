import torch
import numpy as np
import os

from preprocess import preprocess_data
from models import BaselineMLP, PancakeMLP, TowerMLP
from dataset import load_data, create_data_loaders
from trainer import Trainer


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    
    print("="*70)
    print("QUICK DRAW MLP CLASSIFICATION")
    print("="*70)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True
        print(f"\n[GPU] {torch.cuda.get_device_name(0)}")
        print(f"[GPU] Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        print(f"[GPU] CUDA Version: {torch.version.cuda}")
    else:
        print("\n[WARNING] GPU not available - training will be SLOW on CPU")
        print("[INFO] To install CUDA-enabled PyTorch, run:")
        print("  pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
        print("\nContinuing with CPU training...")
    print()
    
    # Preprocessing
    print("\n[1/5] PREPROCESSING DATA")
    print("-"*70)
    
    train_preprocessed = 'processed_data/quickdraw_train_preprocessed.npz'
    test_preprocessed = 'processed_data/quickdraw_test_preprocessed.npz'
    scaler_path = 'scaler.pkl'
    
    if not os.path.exists(train_preprocessed):
        print("Preprocessing training data with augmentation...")
        preprocess_data(
            input_file='processed_data/quickdraw_train.npz',
            output_file=train_preprocessed,
            is_train=True,
            scaler_path=scaler_path,
            augment=True,
            augmentation_factor=2
        )
    else:
        print("Training data already preprocessed")
    
    if not os.path.exists(test_preprocessed):
        print("\nPreprocessing test data...")
        preprocess_data(
            input_file='processed_data/quickdraw_test.npz',
            output_file=test_preprocessed,
            is_train=False,
            scaler_path=scaler_path,
            augment=False
        )
    else:
        print("Test data already preprocessed")
    
    # Load Data
    print("\n[2/5] LOADING DATA")
    print("-"*70)
    
    X_train, y_train, X_test, class_names = load_data(
        data_dir='processed_data',
        preprocessed=True
    )
    
    train_loader, val_loader, test_loader = create_data_loaders(
        X_train, y_train, X_test,
        batch_size=128,
        val_split=0.2,
        random_seed=42
    )
    
    # Initialize Models
    print("\n[3/5] INITIALIZING MODELS")
    print("-"*70)
    
    models = {
        'baseline': BaselineMLP(input_size=784, num_classes=15),
        'pancake': PancakeMLP(input_size=784, num_classes=15, dropout_rate=0.4),
        'tower': TowerMLP(input_size=784, num_classes=15, dropout_rate=0.4)
    }
    
    for name, model in models.items():
        params = model.get_num_parameters()
        print(f"{name.upper():15s}: {params:,} parameters")
    
    # Train Models
    print("\n[4/5] TRAINING MODELS")
    print("-"*70)
    
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"Training on GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = 'cpu'
        print("Training on CPU (No GPU detected)")
    print()
    
    results = {}
    
    for model_name, model in models.items():
        print(f"\nTraining {model_name.upper()}...")
        print("-"*70)
        
        trainer = Trainer(
            model=model,
            device=device,
            learning_rate=0.001,
            l1_lambda=1e-5
        )
        
        history = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=40,
            early_stopping_patience=15,
            early_stop_on='loss'
        )
        
        trainer.save_checkpoint(f'model_{model_name}.pth', len(history['train_loss']), 
                               history['val_acc'][-1])
        
        results[model_name] = {
            'best_val_acc': max(history['val_acc']),
            'final_train_acc': history['train_acc'][-1],
            'final_val_acc': history['val_acc'][-1],
            'best_val_loss': min(history['val_loss']),
            'final_train_loss': history['train_loss'][-1],
            'final_val_loss': history['val_loss'][-1],
            'epochs': len(history['train_loss']),
            'parameters': model.get_num_parameters()
        }
    
    # Results Summary
    print("\n[5/5] RESULTS SUMMARY")
    print("="*70)
    
    for model_name, metrics in results.items():
        print(f"\n{model_name.upper()}")
        print(f"  Parameters:          {metrics['parameters']:,}")
        print(f"  Epochs:              {metrics['epochs']}")
        print(f"  Best Val Acc:        {metrics['best_val_acc']:.2f}%")
        print(f"  Final Train Acc:     {metrics['final_train_acc']:.2f}%")
        print(f"  Final Val Acc:       {metrics['final_val_acc']:.2f}%")
        print(f"  Overfitting:         {metrics['final_train_acc'] - metrics['final_val_acc']:.2f}%")
        print(f"  Best Val Loss:       {metrics['best_val_loss']:.4f}")
    
    # Save results
    import json
    with open('results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*70)
    print("COMPLETED")
    print("="*70)
    print(f"Results saved to: results.json")
    print(f"Models saved: model_baseline.pth, model_pancake.pth, model_tower.pth")


if __name__ == '__main__':
    main()
