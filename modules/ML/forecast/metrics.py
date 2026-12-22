import numpy as np

def rmse(y_true, y_pred):
    """
    Root Mean Squared Error.
    """
    y_true = np.array(y_true, dtype="float64")
    y_pred = np.array(y_pred, dtype="float64")
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred):
    """
    Mean Absolute Error.
    """
    y_true = np.array(y_true, dtype="float64")
    y_pred = np.array(y_pred, dtype="float64")
    return float(np.mean(np.abs(y_true - y_pred)))


def ewma_sigma(returns, lam: float = 0.94):
    """
    Độ lệch chuẩn EWMA (RiskMetrics) quanh 0, return gần nhất có trọng số lớn nhất.
    """
    r = np.asarray(returns, dtype="float64")
    r = r[np.isfinite(r)]
    if r.size == 0:
        return float("nan")
    weights = lam ** np.arange(r.size)[::-1]
    return float(np.sqrt(np.sum(weights * r ** 2) / np.sum(weights)))
