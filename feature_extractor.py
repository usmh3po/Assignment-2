"""
Feature extraction from Quick Draw images.
Extracts geometric and statistical features.
"""

import numpy as np
from scipy.ndimage import sobel, label
from skimage.measure import regionprops
from sklearn.preprocessing import StandardScaler
import pickle


def extract_edge_features(image):
    """Extract edge-related features."""
    sx = sobel(image, axis=0)
    sy = sobel(image, axis=1)
    edge_magnitude = np.hypot(sx, sy)
    
    edges = edge_magnitude > 30
    num_edges = edges.sum()
    edge_density = num_edges / (28 * 28)
    
    edge_mean = edge_magnitude.mean()
    edge_std = edge_magnitude.std()
    edge_max = edge_magnitude.max()
    
    return [num_edges, edge_density, edge_mean, edge_std, edge_max]


def extract_line_features(image):
    """Extract line-based features using Hough-like approach."""
    binary = image > 100
    
    h_projection = binary.sum(axis=1)
    v_projection = binary.sum(axis=0)
    
    h_peaks = (h_projection > 15).sum()
    v_peaks = (v_projection > 15).sum()
    
    h_variance = h_projection.var()
    v_variance = v_projection.var()
    
    d1_sum = np.trace(binary)
    d2_sum = np.trace(np.fliplr(binary))
    
    return [h_peaks, v_peaks, h_variance, v_variance, d1_sum, d2_sum]


def extract_gradient_features(image):
    """Extract gradient-based features."""
    gx = np.gradient(image, axis=1)
    gy = np.gradient(image, axis=0)
    
    grad_magnitude = np.sqrt(gx**2 + gy**2)
    grad_direction = np.arctan2(gy, gx)
    
    grad_mean = grad_magnitude.mean()
    grad_std = grad_magnitude.std()
    grad_max = grad_magnitude.max()
    
    angles_deg = grad_direction * 180 / np.pi
    
    horizontal_mask = (np.abs(angles_deg) < 15) | (np.abs(angles_deg) > 165)
    vertical_mask = (np.abs(angles_deg - 90) < 15) | (np.abs(angles_deg + 90) < 15)
    
    horizontal_grad = (grad_magnitude * horizontal_mask).sum()
    vertical_grad = (grad_magnitude * vertical_mask).sum()
    
    return [grad_mean, grad_std, grad_max, horizontal_grad, vertical_grad]


def extract_curve_features(image):
    """Extract curvature features."""
    gx = np.gradient(image.astype(float), axis=1)
    gy = np.gradient(image.astype(float), axis=0)
    
    gxx = np.gradient(gx, axis=1)
    gyy = np.gradient(gy, axis=0)
    gxy = np.gradient(gx, axis=0)
    
    grad_mag_sq = gx**2 + gy**2 + 1e-8
    
    curvature = (gxx * gy**2 - 2*gxy*gx*gy + gyy*gx**2) / (grad_mag_sq**1.5 + 1e-8)
    curvature = np.clip(curvature, -10, 10)
    
    binary = image > 100
    curve_pixels = curvature[binary]
    
    if len(curve_pixels) > 0:
        small_curve = (np.abs(curve_pixels) < 0.2).sum()
        medium_curve = ((np.abs(curve_pixels) >= 0.2) & (np.abs(curve_pixels) < 0.5)).sum()
        large_curve = (np.abs(curve_pixels) >= 0.5).sum()
        
        curve_mean = curve_pixels.mean()
        curve_std = curve_pixels.std()
    else:
        small_curve = medium_curve = large_curve = 0
        curve_mean = curve_std = 0
    
    return [small_curve, medium_curve, large_curve, curve_mean, curve_std]


def extract_shape_features(image):
    """Extract shape and region features."""
    binary = (image > 100).astype(int)
    
    labeled_image, num_components = label(binary)
    
    if num_components == 0:
        return [0, 0, 0, 0, 0, 0, 0, 0]
    
    regions = regionprops(labeled_image)
    
    if len(regions) == 0:
        return [0, 0, 0, 0, 0, 0, 0, 0]
    
    main_region = max(regions, key=lambda r: r.area)
    
    area = main_region.area
    perimeter = main_region.perimeter if main_region.perimeter > 0 else 1
    eccentricity = main_region.eccentricity
    solidity = main_region.solidity
    
    compactness = (4 * np.pi * area) / (perimeter**2 + 1e-8)
    
    bbox = main_region.bbox
    bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    extent = area / (bbox_area + 1e-8)
    
    centroid_y, centroid_x = main_region.centroid
    
    return [num_components, area, perimeter, eccentricity, solidity, 
            compactness, extent, centroid_y, centroid_x]


def extract_density_features(image):
    """Extract spatial density features."""
    binary = image > 100
    
    total_density = binary.mean()
    
    top_density = binary[:14, :].mean()
    bottom_density = binary[14:, :].mean()
    left_density = binary[:, :14].mean()
    right_density = binary[:, 14:].mean()
    center_density = binary[7:21, 7:21].mean()
    
    quadrants = [
        binary[:14, :14].mean(),
        binary[:14, 14:].mean(),
        binary[14:, :14].mean(),
        binary[14:, 14:].mean()
    ]
    
    return [total_density, top_density, bottom_density, left_density, 
            right_density, center_density] + quadrants


def extract_pixel_statistics(image):
    """Extract basic pixel statistics."""
    non_zero = image[image > 0]
    
    if len(non_zero) > 0:
        pixel_mean = non_zero.mean()
        pixel_std = non_zero.std()
        pixel_median = np.median(non_zero)
    else:
        pixel_mean = pixel_std = pixel_median = 0
    
    return [image.mean(), image.std(), image.max(), pixel_mean, pixel_std, pixel_median]


def extract_texture_features(image):
    """Extract texture features."""
    binary = image > 100
    
    # Count transitions in rows and columns
    row_transitions = np.abs(np.diff(binary.astype(int), axis=1)).sum()
    col_transitions = np.abs(np.diff(binary.astype(int), axis=0)).sum()
    
    # Symmetry using XOR for boolean arrays
    h_symmetry = (binary ^ np.fliplr(binary)).sum()
    v_symmetry = (binary ^ np.flipud(binary)).sum()
    
    return [row_transitions, col_transitions, h_symmetry, v_symmetry]


def extract_features_from_image(image):
    """
    Extract all features from a single image.
    
    Returns:
        Feature vector with 49 features
    """
    if len(image.shape) == 1:
        image = image.reshape(28, 28)
    
    features = []
    
    features.extend(extract_edge_features(image))
    features.extend(extract_line_features(image))
    features.extend(extract_gradient_features(image))
    features.extend(extract_curve_features(image))
    features.extend(extract_shape_features(image))
    features.extend(extract_density_features(image))
    features.extend(extract_pixel_statistics(image))
    features.extend(extract_texture_features(image))
    
    features = np.array(features, dtype=np.float32)
    features = np.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)
    features = np.clip(features, -1e6, 1e6)
    
    return features


def extract_features(images, labels=None):
    """Extract features from multiple images."""
    if len(images.shape) == 2 and images.shape[1] == 784:
        images = images.reshape(-1, 28, 28)
    
    n_samples = len(images)
    feature_list = []
    
    print(f"Extracting features from {n_samples} images...")
    
    for i in range(n_samples):
        if i % 5000 == 0:
            print(f"  Progress: {i}/{n_samples}")
        
        features = extract_features_from_image(images[i])
        feature_list.append(features)
    
    features_array = np.array(feature_list)
    
    print(f"Extracted {features_array.shape[1]} features per image")
    print(f"Feature shape: {features_array.shape}")
    
    return features_array, labels


def preprocess_features(train_file, test_file, output_train='features_train.npz', 
                       output_test='features_test.npz', scaler_path='feature_scaler.pkl'):
    """Complete preprocessing pipeline with feature extraction."""
    print("="*70)
    print("FEATURE EXTRACTION PREPROCESSING")
    print("="*70)
    
    print("\nLoading training data...")
    train_data = np.load(train_file)
    X_train = train_data['x_train']
    y_train = train_data['y_train']
    class_names = train_data['class_names']
    
    print("\nExtracting training features...")
    train_features, y_train = extract_features(X_train, y_train)
    
    print("\nLoading test data...")
    test_data = np.load(test_file)
    X_test = test_data['test_images']
    
    print("\nExtracting test features...")
    test_features, _ = extract_features(X_test, None)
    
    print("\nCleaning features...")
    train_features = np.nan_to_num(train_features, nan=0.0, posinf=1e6, neginf=-1e6)
    test_features = np.nan_to_num(test_features, nan=0.0, posinf=1e6, neginf=-1e6)
    
    print(f"Feature stats - Min: {train_features.min():.2f}, Max: {train_features.max():.2f}")
    
    print("\nStandardizing features...")
    scaler = StandardScaler()
    train_features_scaled = scaler.fit_transform(train_features)
    test_features_scaled = scaler.transform(test_features)
    
    print(f"Scaled - Mean: {train_features_scaled.mean():.4f}, Std: {train_features_scaled.std():.4f}")
    
    print(f"\nSaving feature scaler to {scaler_path}...")
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"Saving training features to {output_train}...")
    np.savez_compressed(output_train, 
                       x_train=train_features_scaled,
                       y_train=y_train,
                       class_names=class_names)
    
    print(f"Saving test features to {output_test}...")
    np.savez_compressed(output_test,
                       test_images=test_features_scaled)
    
    print("\nFeature extraction complete!")
    print(f"  Feature dimension: {train_features_scaled.shape[1]}")
    print(f"  Training samples: {len(train_features_scaled)}")
    print(f"  Test samples: {len(test_features_scaled)}")
    
    return train_features_scaled, y_train, test_features_scaled, class_names


if __name__ == '__main__':
    preprocess_features(
        train_file='processed_data/quickdraw_train.npz',
        test_file='processed_data/quickdraw_test.npz',
        output_train='features_train.npz',
        output_test='features_test.npz',
        scaler_path='feature_scaler.pkl'
    )
