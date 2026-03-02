import torch
import numpy as np
from feature_model import TowerFeatureMLP
from dataset import QuickDrawDataset
from torch.utils.data import DataLoader


def generate_csv_predictions(model_path, output_csv):
    """Generate predictions from feature-based Tower model."""
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load test features
    test_data = np.load('features_test.npz')
    X_test = test_data['test_images']
    
    input_size = X_test.shape[1]
    
    # Create test loader
    test_dataset = QuickDrawDataset(X_test, labels=None)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Load model
    model = TowerFeatureMLP(input_size=input_size, num_classes=15)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Generate predictions
    predictions = []
    with torch.no_grad():
        for batch in test_loader:
            if isinstance(batch, tuple):
                images, _ = batch
            else:
                images = batch
            
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            predictions.extend(predicted.cpu().numpy())
    
    predictions = np.array(predictions)
    
    # Save as CSV (single line, comma-separated)
    with open(output_csv, 'w') as f:
        f.write(','.join(map(str, predictions)))
    
    # Print for terminal
    print(f"\nPredictions ({len(predictions)} samples):")
    print(','.join(map(str, predictions)))
    
    print(f"\n\nSaved to: {output_csv}")
    
    return predictions


if __name__ == '__main__':
    print("="*70)
    print("GENERATING FEATURE-BASED TOWER MODEL PREDICTIONS")
    print("="*70)
    
    predictions = generate_csv_predictions(
        model_path='model_feature_tower_features.pth',
        output_csv='predictions_feature_tower.csv'
    )
    
    print("\n" + "="*70)
    print(f"Total predictions: {len(predictions)}")
    print(f"Unique classes: {np.unique(predictions)}")
    print("="*70)
