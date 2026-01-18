import numpy as np
from skimage.metrics import structural_similarity as ssim
from scipy.stats import wasserstein_distance

def calculate_mse(y_true, y_pred):
    """
    Calculates Mean Squared Error (MSE).
    
    Args:
        y_true (np.ndarray): Ground truth field (2D).
        y_pred (np.ndarray): Predicted field (2D).
        
    Returns:
        float: MSE value.
    """
    return np.mean((y_true - y_pred) ** 2)

def calculate_ssim(y_true, y_pred):
    """
    Calculates Structural Similarity Index (SSIM).
    
    Args:
        y_true (np.ndarray): Ground truth field (2D).
        y_pred (np.ndarray): Predicted field (2D).
        
    Returns:
        float: SSIM value.
    """
    # Since our data is [0, 1], data_range=1.0.
    return ssim(y_true, y_pred, data_range=1.0)

def calculate_emd(y_true, y_pred):
    """
    Calculates Earth Mover's Distance (EMD) / Wasserstein Distance.
    
    Args:
        y_true (np.ndarray): Ground truth field (2D).
        y_pred (np.ndarray): Predicted field (2D).
        
    Returns:
        float: EMD value.
    """
    # EMD is typically 1D in scipy implementation. 
    # Flattening distributions treats them as 1D probability masses.
    return wasserstein_distance(y_true.flatten(), y_pred.flatten())
