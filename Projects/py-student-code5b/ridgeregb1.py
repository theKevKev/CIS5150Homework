import numpy as np

def ridgeregb1(X: np.ndarray, y: np.ndarray, K: float) -> tuple[np.ndarray, float, np.ndarray, float, np.ndarray]:
    """
    Ridge regression 
    b is not penalized
    Uses the KKT equations
    X is an m x n matrix, y a m x 1 colum vector
    weight vector w, intercept b
    Solution in terms of the dual variables
    This version does not display the solution

    Warning: in Python, handling both n=1 and n>1 together takes some trickery - you may need to use np.newaxis to expand dims
    """

    if X.ndim == 1:
        X = X[:, np.newaxis]
        
    m, n = X.shape
    
    matrix = np.block([
        [X @ X.T + K * np.eye(m), np.ones((m, 1))], 
        [np.ones((1, m)), np.zeros((1, 1))]
    ])
    rhs = np.append(y, 0)
    solution = np.linalg.solve(matrix, rhs)
    alpha = solution[:-1]
    mu = solution[-1].item()

    w = X.T @ alpha
    b = mu
    xi = K * alpha
    xi_norm = np.linalg.norm(xi)
    
    return w, b, xi, xi_norm, alpha
