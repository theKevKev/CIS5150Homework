import numpy as np

def ridgeregv2(X: np.ndarray, y: np.ndarray, K: float) -> tuple[np.ndarray, float, float, np.ndarray, float]:
    """
    Ridge regression minimizing w and b
    b is penalized
    X is an m x n matrix, y a m x 1 colum vector
    weight vector w, intercept b
    Solution in terms of the primal variables
    And also in terms of the dual variable alph
    """
    if X.ndim == 1:
        X = X[:, np.newaxis]
    
    m, n = X.shape
    
    X1 = np.hstack([X, np.ones((m, 1))])
    alpha = np.linalg.solve(X1 @ X1.T + K * np.eye(m), y)
    solution = X1.T @ alpha
    
    w = solution[:-1]
    b = solution[-1].item()
    
    residuals = K * alpha
        
    w_norm = np.linalg.norm(w)
    residual_norm = np.linalg.norm(residuals)
    
    return w, w_norm, b, residuals, residual_norm
