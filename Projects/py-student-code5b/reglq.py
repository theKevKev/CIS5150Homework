import numpy as np

def reglq(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray, float]:
    """
    Regression minimizing w and b
    X is an m x n matrix, y a m x 1 colum vector
    weight vector w, intercept b
    Computes the least squares solution using the pseudo inverse
    """
    if X.ndim == 1:
        X = X[:, np.newaxis]
        y = y.reshape(-1, 1)
        
    m, n = X.shape
        
    X1 = np.hstack([X, np.ones((m, 1))])
    X1_pinv = np.linalg.pinv(X1)
    
    solution = X1_pinv @ y
    
    w = solution[:-1]
    b = solution[-1].item()
    residuals = y - X @ w - b
    
    w_norm = np.linalg.norm(w)
    residual_norm = np.linalg.norm(residuals)
    
    return w, w_norm, b, residuals, residual_norm