import numpy as np

def ridgeregv1(X: np.ndarray, y: np.ndarray, K: float) -> tuple[np.ndarray, float, float, np.ndarray, float]:
    """
    Ridge regression with centered data
    b is not penalized
    X is an m x n matrix, y a m x 1 colum vector
    weight vector w, intercept b
    Solution in terms of the primal variables

    Warning: in Python, handling both n=1 and n>1 together takes some trickery - you may need to use np.newaxis to expand dims
    """
    if X.ndim == 1:
        X = X[:, np.newaxis]
    
    m, n = X.shape
    
    X_centered = X - X.mean(axis=0)
    y_centered = y - y.mean()
    
    w = X_centered.T @ np.linalg.inv(X_centered @ X_centered.T + K * np.eye(m)) @ y_centered
    b = y.mean() - (X.mean(axis=0) @ w).item()
    
    w_norm = np.linalg.norm(w)
    residuals = y_centered - X_centered @ w
    residual_norm = np.linalg.norm(residuals)
    
    return w, w_norm, b, residuals, residual_norm
