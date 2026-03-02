import torch
import numpy as np
from models import PancakeMLP, TowerMLP
from dataset import load_data, QuickDrawDataset
from torch.utils.data import DataLoader


def generate_csv_predictions(model_path, model_class, output_csv):
    """Generate predictions and save as CSV."""
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load test data
    _, _, X_test, class_names = load_data(data_dir='processed_data', preprocessed=True)
    
    # Create test loader
    test_dataset = QuickDrawDataset(X_test, labels=None)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Load model
    model = model_class(input_size=784, num_classes=15)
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
    
    # Save as CSV
    np.savetxt(output_csv, predictions, fmt='%d', delimiter=',', newline=',')
    
    # Print for terminal
    print(f"\nPredictions ({len(predictions)} samples):")
    print(','.join(map(str, predictions)))
    
    print(f"\nSaved to: {output_csv}")
    
    return predictions


if __name__ == '__main__':
    print("="*70)
    print("GENERATING TEST SET PREDICTIONS")
    print("="*70)
    
    # Pancake predictions
    print("\n[1/2] Pancake MLP Predictions")
    print("-"*70)
    pancake_pred = generate_csv_predictions(
        model_path='model_pancake.pth',
        model_class=PancakeMLP,
        output_csv='predictions_pancake.csv'
    )
    
    # Tower predictions
    print("\n[2/2] Tower MLP Predictions")
    print("-"*70)
    tower_pred = generate_csv_predictions(
        model_path='model_tower.pth',
        model_class=TowerMLP,
        output_csv='predictions_tower.csv'
    )
    
    print("\n" + "="*70)
    print("COMPLETED")
    print("="*70)
    print("Files created:")
    print("  - predictions_pancake.csv")
    print("  - predictions_tower.csv")
