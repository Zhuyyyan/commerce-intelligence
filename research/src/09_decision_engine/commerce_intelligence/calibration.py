import numpy as np
from scipy.special import logit, expit
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression


def score(p):
    return logit(np.clip(p,1e-6,1-1e-6))


def fit_oof(o):
    p,y = o.Probability.to_numpy(),o.Revenue.to_numpy()
    X = np.column_stack((np.ones(len(y)),score(p)))
    def objective(ab):
        z = X@ab
        return (np.logaddexp(0,z)-y*z).mean(), X.T@(expit(z)-y)/len(y)
    fit = minimize(objective,[0.,1.],jac=True,method='BFGS',tol=1e-10)
    if max(abs(fit.jac))>=1e-7:
        raise RuntimeError('Platt MLE did not converge')
    iso = IsotonicRegression(out_of_bounds='clip').fit(p,y)
    return {'platt':fit.x.tolist(),'isotonic':{'x':iso.X_thresholds_.tolist(),'y':iso.y_thresholds_.tolist()}}


def transform(p,kind,params):
    if kind=='raw':
        return p
    if kind=='platt':
        a,b=params['platt']
        return expit(a+b*score(p))
    if kind=='isotonic':
        return np.interp(p,params['isotonic']['x'],params['isotonic']['y'])
    raise ValueError('Unknown probability type')
