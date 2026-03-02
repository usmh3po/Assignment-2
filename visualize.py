"""
Visualization utilities for training results and model analysis.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import os


def plot_training_history(history_file, save_path=None):
    """
    Plot training and validation curves from history file.
    
    Args:
        history_file (str): Path to JSON history file
        save_path (str): Path to save the plot (if None, displays plot)
    """
    # Load history
    with open(history_file, 'r') as f:
        history = json.load(f)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot loss
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot accuracy
    ax2.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # Add summary text
    best_val_acc = max(history['val_acc'])
    best_epoch = history['val_acc'].index(best_val_acc) + 1
    final_train_acc = history['train_acc'][-1]
    final_val_acc = history['val_acc'][-1]
    
    summary_text = f"Best Val Acc: {best_val_acc:.2f}% (Epoch {best_epoch})\n"
    summary_text += f"Final: Train {final_train_acc:.2f}% | Val {final_val_acc:.2f}%\n"
    summary_text += f"Overfitting: {final_train_acc - final_val_acc:.2f}%"
    
    fig.text(0.5, 0.02, summary_text, ha='center', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_model_comparison(model_names, output_file='model_comparison.png'):
    """
    Plot comparison of different models.
    
    Args:
        model_names (list): List of model names to compare
        output_file (str): Path to save the comparison plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    for idx, model_name in enumerate(model_names):
        history_file = f'history_{model_name}.json'
        
        if not os.path.exists(history_file):
            print(f"Warning: {history_file} not found, skipping {model_name}")
            continue
        
        with open(history_file, 'r') as f:
            history = json.load(f)
        
        epochs = range(1, len(history['train_loss']) + 1)
        color = colors[idx % len(colors)]
        
        # Plot training loss
        axes[0, 0].plot(epochs, history['train_loss'], 
                       color=color, label=model_name, linewidth=2)
        
        # Plot validation loss
        axes[0, 1].plot(epochs, history['val_loss'], 
                       color=color, label=model_name, linewidth=2)
        
        # Plot training accuracy
        axes[1, 0].plot(epochs, history['train_acc'], 
                       color=color, label=model_name, linewidth=2)
        
        # Plot validation accuracy
        axes[1, 1].plot(epochs, history['val_acc'], 
                       color=color, label=model_name, linewidth=2)
    
    # Configure subplots
    axes[0, 0].set_title('Training Loss', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_title('Validation Loss', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_title('Training Accuracy', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_title('Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy (%)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Model Comparison', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Comparison plot saved to: {output_file}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, save_path='confusion_matrix.png'):
    """
    Plot confusion matrix.
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        class_names (np.ndarray): Class names
        save_path (str): Path to save the plot
    """
    from sklearn.metrics import confusion_matrix
    import seaborn as sns
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to: {save_path}")
    plt.close()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize training results')
    parser.add_argument('--history', type=str, help='Path to history JSON file')
    parser.add_argument('--compare', nargs='+', help='Model names to compare')
    parser.add_argument('--output', type=str, default='plot.png',
                       help='Output file path')
    
    args = parser.parse_args()
    
    if args.history:
        # Plot single model history
        plot_training_history(args.history, save_path=args.output)
    elif args.compare:
        # Plot model comparison
        plot_model_comparison(args.compare, output_file=args.output)
    else:
        # Default: try to plot all available histories
        model_names = []
        for model in ['baseline', 'pancake', 'tower']:
            if os.path.exists(f'history_{model}.json'):
                model_names.append(model)
        
        if model_names:
            print(f"Found histories for: {', '.join(model_names)}")
            
            # Plot individual histories
            for model_name in model_names:
                plot_training_history(
                    f'history_{model_name}.json',
                    save_path=f'plot_{model_name}.png'
                )
            
            # Plot comparison if multiple models
            if len(model_names) > 1:
                plot_model_comparison(model_names)
        else:
            print("No training history files found.")
            print("Train a model first using: python main.py")
