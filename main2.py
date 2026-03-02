import torch
import numpy as np
import os
import json

from feature_extractor import preprocess_features
from feature_model import PancakeFeatureMLP, TowerFeatureMLP
from dataset import create_data_loaders
from trainer import Trainer


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True
    
    print("="*70)
    print("FEATURE-BASED QUICK DRAW CLASSIFICATION")
    print("="*70)
    
    # Feature extraction
    print("\n[1/4] EXTRACTING FEATURES")
    print("-"*70)
    
    features_train = 'features_train.npz'
    features_test = 'features_test.npz'
    scaler_path = 'feature_scaler.pkl'
    
    if not os.path.exists(features_train):
        X_train, y_train, X_test, class_names = preprocess_features(
            train_file='processed_data/quickdraw_train.npz',
            test_file='processed_data/quickdraw_test.npz',
            output_train=features_train,
            output_test=features_test,
            scaler_path=scaler_path
        )
    else:
        print("Features already extracted")
        train_data = np.load(features_train)
        test_data = np.load(features_test)
        X_train = train_data['x_train']
        y_train = train_data['y_train']
        X_test = test_data['test_images']
        class_names = train_data['class_names']
        print(f"Loaded features: {X_train.shape[1]} features per sample")
    
    # Create data loaders
    print("\n[2/4] CREATING DATA LOADERS")
    print("-"*70)
    
    train_loader, val_loader, test_loader = create_data_loaders(
        X_train, y_train, X_test,
        batch_size=128,
        val_split=0.2,
        random_seed=42
    )
    
    # Initialize models
    print("\n[3/4] INITIALIZING MODELS")
    print("-"*70)
    
    input_size = X_train.shape[1]
    
    models = {
        'pancake_features': PancakeFeatureMLP(input_size=input_size, num_classes=15, dropout_rate=0.3),
        'tower_features': TowerFeatureMLP(input_size=input_size, num_classes=15, dropout_rate=0.2)
    }
    
    for name, model in models.items():
        params = model.get_num_parameters()
        print(f"{name.upper():20s}: {params:,} parameters")
    
    # Train models
    print("\n[4/4] TRAINING MODELS")
    print("-"*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")
    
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
            early_stopping_patience=10,
            early_stop_on='loss'
        )
        
        trainer.save_checkpoint(f'model_feature_{model_name}.pth', 
                               len(history['train_loss']), 
                               history['val_acc'][-1])
        
        results[model_name] = {
            'best_val_acc': max(history['val_acc']),
            'final_train_acc': history['train_acc'][-1],
            'final_val_acc': history['val_acc'][-1],
            'best_val_loss': min(history['val_loss']),
            'epochs': len(history['train_loss']),
            'parameters': model.get_num_parameters()
        }
    
    # Results summary
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    
    for model_name, metrics in results.items():
        print(f"\n{model_name.upper()}")
        print(f"  Parameters:      {metrics['parameters']:,}")
        print(f"  Epochs:          {metrics['epochs']}")
        print(f"  Best Val Acc:    {metrics['best_val_acc']:.2f}%")
        print(f"  Final Train Acc: {metrics['final_train_acc']:.2f}%")
        print(f"  Final Val Acc:   {metrics['final_val_acc']:.2f}%")
        print(f"  Overfitting:     {metrics['final_train_acc'] - metrics['final_val_acc']:.2f}%")
    
    with open('feature_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*70)
    print("COMPLETED")
    print("="*70)
    print("Results saved to: feature_results.json")


if __name__ == '__main__':
    main()
