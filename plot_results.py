import torch
import numpy as np
import matplotlib.pyplot as plt
import os


def extract_history_from_checkpoint(checkpoint_path):
    """Extract training history from checkpoint file."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if 'history' in checkpoint:
        return checkpoint['history']
    return None


def plot_single_model(history, model_name, save_path):
    """Plot training curves for a single model."""
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))


    # Training Loss
    ax1.plot(epochs, history['train_loss'], 'b-', linewidth=2, label='Train Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title(f'{model_name} - Training Loss')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Validation Loss
    ax2.plot(epochs, history['val_loss'], 'r-', linewidth=2, label='Val Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title(f'{model_name} - Validation Loss')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Training Accuracy
    ax3.plot(epochs, history['train_acc'], 'b-', linewidth=2, label='Train Acc')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Accuracy (%)')
    ax3.set_title(f'{model_name} - Training Accuracy')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # Validation Accuracy
    ax4.plot(epochs, history['val_acc'], 'r-', linewidth=2, label='Val Acc')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Accuracy (%)')
    ax4.set_title(f'{model_name} - Validation Accuracy')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    # Add summary
    best_val_acc = max(history['val_acc'])
    best_epoch = history['val_acc'].index(best_val_acc) + 1
    summary = f"Best Val Acc: {best_val_acc:.2f}% @ Epoch {best_epoch}"
    fig.suptitle(f'{model_name}\n{summary}', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_comparison(histories, model_names, save_path):
    """Plot comparison of all models."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    
    for idx, (history, name) in enumerate(zip(histories, model_names)):
        epochs = range(1, len(history['train_loss']) + 1)
        color = colors[idx % len(colors)]
        
        ax1.plot(epochs, history['train_loss'], color=color, linewidth=2, label=name)
        ax2.plot(epochs, history['val_loss'], color=color, linewidth=2, label=name)
        ax3.plot(epochs, history['train_acc'], color=color, linewidth=2, label=name)
        ax4.plot(epochs, history['val_acc'], color=color, linewidth=2, label=name)
    
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss Comparison')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('Validation Loss Comparison')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Accuracy (%)')
    ax3.set_title('Training Accuracy Comparison')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Accuracy (%)')
    ax4.set_title('Validation Accuracy Comparison')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    plt.suptitle('Model Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def main():
    print("="*70)
    print("PLOTTING TRAINING RESULTS")
    print("="*70)
    
    model_files = {
        'Baseline': 'model_baseline.pth',
        'Pancake': 'model_pancake.pth',
        'Tower': 'model_tower.pth',
        'Pancake Features': 'model_feature_pancake_features.pth',
        'Tower Features': 'model_feature_tower_features.pth'
    }
    
    histories = []
    names = []
    
    for model_name, checkpoint_path in model_files.items():
        if os.path.exists(checkpoint_path):
            print(f"\nProcessing {model_name}...")
            history = extract_history_from_checkpoint(checkpoint_path)
            
            if history:
                histories.append(history)
                names.append(model_name)
                
                # Plot individual model
                plot_single_model(history, model_name, f'plot_{model_name.lower().replace(" ", "_")}.png')
                
                # Print summary
                print(f"  Epochs: {len(history['train_loss'])}")
                print(f"  Best Val Acc: {max(history['val_acc']):.2f}%")
                print(f"  Final Train Acc: {history['train_acc'][-1]:.2f}%")
                print(f"  Final Val Acc: {history['val_acc'][-1]:.2f}%")
            else:
                print(f"  No history found in {checkpoint_path}")
        else:
            print(f"\nSkipping {model_name} (file not found)")
    
    # Plot comparison of all models
    if len(histories) > 1:
        print("\nCreating comparison plot (all models)...")
        plot_comparison(histories, names, 'plot_comparison_all.png')
    
    # Plot comparison of only baseline, pancake, tower
    main_models = ['Baseline', 'Pancake', 'Tower']
    main_histories = []
    main_names = []
    
    for name, hist in zip(names, histories):
        if name in main_models:
            main_histories.append(hist)
            main_names.append(name)
    
    if len(main_histories) == 3:
        print("\nCreating comparison plot (Baseline, Pancake, Tower only)...")
        plot_comparison(main_histories, main_names, 'plot_comparison_main_models.png')
    
    print("\n" + "="*70)
    print("PLOTTING COMPLETED")
    print("="*70)
    print(f"Generated {len(names)} individual plots + 2 comparison plots")


if __name__ == '__main__':
    main()
