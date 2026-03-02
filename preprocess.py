"""
Preprocessing script for Quick Draw dataset.
Handles data augmentation, flattening, normalization, and standardization.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.ndimage import zoom, shift
import pickle
import os
import argparse


def augment_images(images, augmentation_factor=2):
    """
    Apply data augmentation to images.
    Augmentations: zoom, crop, shift, flip/mirror
    """
    if len(images.shape) == 2:
        images = images.reshape(-1, 28, 28)
    
    n_samples = len(images)
    augmented = [images]
    
    print(f"Applying data augmentation (factor={augmentation_factor})...")
    
    for i in range(augmentation_factor - 1):
        aug_batch = []
        for img in images:
            choice = np.random.randint(0, 5)
            
            if choice == 0:  # Zoom in
                zoomed = zoom(img, 1.2, order=1)
                center = zoomed.shape[0] // 2
                start = center - 14
                aug_img = zoomed[start:start+28, start:start+28]
            
            elif choice == 1:  # Random shift
                shift_x = np.random.randint(-3, 4)
                shift_y = np.random.randint(-3, 4)
                aug_img = shift(img, [shift_y, shift_x], mode='constant', cval=0)
            
            elif choice == 2:  # Random crop and resize
                crop_size = np.random.randint(24, 28)
                start_x = np.random.randint(0, 28 - crop_size + 1)
                start_y = np.random.randint(0, 28 - crop_size + 1)
                cropped = img[start_y:start_y+crop_size, start_x:start_x+crop_size]
                aug_img = zoom(cropped, 28/crop_size, order=1)
            
            elif choice == 3:  # Horizontal flip (mirror)
                aug_img = np.fliplr(img)
            
            else:  # Vertical flip (upside down)
                aug_img = np.flipud(img)
            
            aug_batch.append(aug_img)
        
        augmented.append(np.array(aug_batch))
    
    result = np.concatenate(augmented, axis=0)
    print(f"Augmented from {n_samples} to {len(result)} samples")
    
    return result


def preprocess_data(input_file, output_file=None, is_train=True, scaler_path='scaler.pkl', 
                   augment=False, augmentation_factor=2):
    """
    Preprocess Quick Draw dataset with optional augmentation.
    
    Args:
        input_file (str): Path to input .npz file
        output_file (str): Path to output .npz file
        is_train (bool): Training data (fit scaler) or test data (use scaler)
        scaler_path (str): Path to save/load StandardScaler
        augment (bool): Apply data augmentation (only for training)
        augmentation_factor (int): Augmentation multiplier
    
    Returns:
        dict: Preprocessed data
    """
    print(f"Loading data from {input_file}...")
    data = np.load(input_file)
    
    # Detect the keys in the file
    keys = list(data.keys())
    print(f"Available keys: {keys}")
    
    # Extract images and labels based on available keys
    if 'x_train' in keys:
        images = data['x_train']
        labels = data['y_train']
        class_names = data['class_names'] if 'class_names' in keys else None
    elif 'test_images' in keys:
        images = data['test_images']
        labels = None
        class_names = None
    elif 'images' in keys:
        images = data['images']
        labels = data['labels'] if 'labels' in keys else None
        class_names = None
    else:
        raise ValueError(f"Unexpected data structure. Available keys: {keys}")
    
    print(f"Original shape: {images.shape}")
    print(f"Number of samples: {len(images)}")
    if labels is not None:
        print(f"Number of labels: {len(labels)}")
    print(f"Pixel value range: [{images.min()}, {images.max()}]")
    
    # Step 1: Data augmentation (before flattening, only for training)
    if augment and is_train:
        if len(images.shape) == 2:
            images = images.reshape(-1, 28, 28)
        
        augmented_images = augment_images(images, augmentation_factor)
        
        if labels is not None:
            labels = np.tile(labels, augmentation_factor)
            print(f"Labels replicated to match augmented data: {labels.shape}")
        
        images = augmented_images
    
    # Step 2: Flatten if needed (check if already flattened)
    if len(images.shape) == 3:  # Shape: (n_samples, 28, 28)
        n_samples = images.shape[0]
        images_flattened = images.reshape(n_samples, -1)  # Shape: (n_samples, 784)
        print(f"Flattened shape: {images_flattened.shape}")
    elif len(images.shape) == 2:  # Already flattened: (n_samples, 784)
        images_flattened = images
        print(f"Data already flattened: {images_flattened.shape}")
    else:
        raise ValueError(f"Unexpected image shape: {images.shape}")
    
    # Step 3: Normalize pixel values from [0, 255] to [0, 1]
    images_normalized = images_flattened.astype(np.float32) / 255.0
    print(f"Normalized pixel value range: [{images_normalized.min():.4f}, {images_normalized.max():.4f}]")
    
    # Step 4: Standardization using StandardScaler
    if is_train:
        print("Fitting StandardScaler on training data...")
        scaler = StandardScaler()
        images_standardized = scaler.fit_transform(images_normalized)
        
        # Save the scaler for use with test data
        print(f"Saving scaler to {scaler_path}...")
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        print("Scaler saved successfully.")
    else:
        print(f"Loading existing scaler from {scaler_path}...")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(
                f"Scaler file not found at {scaler_path}. "
                "Please preprocess training data first to create the scaler."
            )
        
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        
        print("Transforming test data using fitted scaler...")
        images_standardized = scaler.transform(images_normalized)
    
    print(f"Standardized data - Mean: {images_standardized.mean():.4f}, Std: {images_standardized.std():.4f}")
    
    # Prepare output
    if is_train:
        processed_data = {
            'x_train': images_standardized,
            'y_train': labels
        }
        if class_names is not None:
            processed_data['class_names'] = class_names
    else:
        if labels is not None:
            processed_data = {
                'x_test': images_standardized,
                'y_test': labels
            }
        else:
            processed_data = {
                'test_images': images_standardized
            }
    
    # Save preprocessed data
    if output_file is None:
        output_file = input_file.replace('.npz', '_preprocessed.npz')
    
    print(f"Saving preprocessed data to {output_file}...")
    np.savez_compressed(output_file, **processed_data)
    print("Preprocessing complete!")
    
    return processed_data


def main():
    parser = argparse.ArgumentParser(description='Preprocess Quick Draw dataset')
    parser.add_argument('input_file', type=str, help='Path to input .npz file')
    parser.add_argument('--output_file', type=str, default=None,
                        help='Path to output .npz file (default: input_file with _preprocessed suffix)')
    parser.add_argument('--is_train', action='store_true',
                        help='Flag to indicate training data (will fit scaler)')
    parser.add_argument('--is_test', action='store_true',
                        help='Flag to indicate test data (will use existing scaler)')
    parser.add_argument('--scaler_path', type=str, default='scaler.pkl',
                        help='Path to save/load StandardScaler (default: scaler.pkl)')
    
    args = parser.parse_args()
    
    # Determine if this is training or test data
    if args.is_train and args.is_test:
        raise ValueError("Cannot specify both --is_train and --is_test")
    
    if args.is_test:
        is_train = False
    elif args.is_train:
        is_train = True
    else:
        # Auto-detect based on filename
        if 'train' in args.input_file.lower():
            is_train = True
            print("Auto-detected: Training data")
        elif 'test' in args.input_file.lower():
            is_train = False
            print("Auto-detected: Test data")
        else:
            raise ValueError(
                "Cannot determine if this is training or test data. "
                "Please specify --is_train or --is_test flag."
            )
    
    preprocess_data(
        input_file=args.input_file,
        output_file=args.output_file,
        is_train=is_train,
        scaler_path=args.scaler_path
    )


if __name__ == '__main__':
    main()
