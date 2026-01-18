import numpy as np

def calculate_derivatives(field):
    """
    Computes numerical second derivatives (Hessian components) of the field.
    f_xx, f_yy, f_xy
    """
    # Use gradient of gradient
    dy, dx = np.gradient(field)
    f_xx = np.gradient(dx, axis=1) # Second derivative wrt x
    f_yy = np.gradient(dy, axis=0) # Second derivative wrt y
    
    # Mixed derivative f_xy
    f_xy = np.gradient(dx, axis=0)
    
    return f_xx, f_yy, f_xy

def calculate_importance_map(reconstruction, ground_truth, alpha=1.0, beta=1.0, epsilon_stability=1e-6):
    """
    Calculates the ACESP importance score for each pixel.
    
    Args:
        reconstruction (np.ndarray): Predicted 2D field.
        ground_truth (np.ndarray): True 2D field (for error calculation in simulation).
        alpha (float): Scaling factor for curvature.
        beta (float): Scaling factor for error.
        epsilon_stability (float): Small constant to avoid division by zero.
        
    Returns:
        np.ndarray: Importance map of same shape as input.
    """
    # 1. Compute Curvature Term D
    # Based on: D = (1 + alpha * f_xx)(1 + alpha * f_yy) - (alpha * f_xy)^2
    f_xx, f_yy, f_xy = calculate_derivatives(reconstruction)
    
    term1 = (1 + alpha * f_xx)
    term2 = (1 + alpha * f_yy)
    term3 = (alpha * f_xy) ** 2
    
    D = term1 * term2 - term3
    
    # 2. Compute Prediction Error epsilon (varepsilon)
    # epsilon = |f - f_hat|
    prediction_error = np.abs(ground_truth - reconstruction)
    
    # 3. Compute Importance Score
    # Score = ((beta * error) / (D + epsilon_stability))^3
    
    numerator = beta * prediction_error
    denominator = D + epsilon_stability
    
    base_score = numerator / denominator
    
    # ** 3
    importance = np.power(base_score, 3)
    
    return np.abs(importance) 

def select_next_point(importance_map, current_mask):
    """
    Selects the coordinates (x, y) with the highest importance score,
    excluding locations that are already sampled.
    
    Args:
        importance_map (np.ndarray): 2D map of importance scores.
        current_mask (np.ndarray): 2D binary mask (1 = sampled).
        
    Returns:
        tuple: (row, col) of the selected point.
    """
    # Mask out already sampled points by setting importance to -infinity
    masked_importance = importance_map.copy()
    masked_importance[current_mask == 1] = -np.inf
    
    # Find index of maximum value
    flat_idx = np.argmax(masked_importance)
    row = flat_idx // importance_map.shape[1]
    col = flat_idx % importance_map.shape[1]
    
    return int(row), int(col)
