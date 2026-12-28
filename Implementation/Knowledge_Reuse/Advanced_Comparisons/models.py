"""Small target regressors, masked representation learning and calendar priors."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler


Y = "target_retention_pp"
REF = ["baseline_ah","origin_age_days","origin_retention_pp"]
HORIZON = {"stroebl_calendar":42., "bahrke_calendar":60.}


def matrix(frame):
    return frame[REF].to_numpy(dtype=float)


def interval(cal,pred):
    if cal.empty:
        return np.inf,0
    r = pd.Series(np.abs(cal[Y].to_numpy()-pred),index=cal.index).groupby(cal.condition).max()
    rank = int(np.ceil((len(r)+1)*.9))
    return (np.sort(r)[rank-1] if rank<=len(r) else np.inf),len(r)


def estimate(kind,x,y,xx):
    scale = StandardScaler().fit(x)
    if kind=="lr":
        model = LinearRegression()
    elif kind=="gp":
        model = GaussianProcessRegressor(kernel=Matern(2.5,"fixed",nu=1.5)+WhiteKernel(.15,"fixed"),
                                         alpha=1e-8,normalize_y=True,optimizer=None)
    else:
        model = Ridge(alpha=1.)
    return model.fit(scale.transform(x),y).predict(scale.transform(xx))


def normalized(v):
    return (v[:,[0]]-v[:,1:-1])/(v[:,[0]]-v[:,[-1]])


def signature(baseline,issue):
    return normalized(issue)-normalized(baseline)


class Masked:
    """Learn low-rank directions that reconstruct alternating withheld voltage bands."""

    def __init__(self,x):
        self.scale = StandardScaler().fit(x)
        z = self.scale.transform(x)
        self.views = []
        for offset in range(2):
            view, hidden = z[:,offset::2], z[:,1-offset::2]
            coef = np.linalg.solve(view.T@view+2*np.eye(view.shape[1]),view.T@hidden)
            # Two directions, selected solely for reconstruction of the hidden view.
            basis = np.linalg.svd(coef,full_matrices=False)[0][:,:2]
            self.views.append(basis)

    def transform(self,x):
        z = self.scale.transform(x)
        return np.column_stack([z[:,j::2]@basis for j,basis in enumerate(self.views)])

    def reconstruct(self,train,held):
        x,z = self.scale.transform(train),self.scale.transform(held)
        errors=[]
        for i,basis in enumerate(self.views):
            predictors = x[:,i::2]@basis
            coef = np.linalg.solve(predictors.T@predictors+2*np.eye(2),predictors.T@x[:,1-i::2])
            errors.extend(((z[:,i::2]@basis@coef-z[:,1-i::2])**2).ravel())
        return float(np.sqrt(np.mean(errors)))


def pca_transform(x):
    scale=StandardScaler().fit(x)
    pca=PCA(n_components=4,svd_solver="full").fit(scale.transform(x))
    return lambda xx:pca.transform(scale.transform(xx))


def pooled(x):
    return x.reshape(-1,4,3).mean(axis=-1)


def prior_fade(frame,dataset,exponent):
    age = frame.origin_age_days.to_numpy()
    return (frame.origin_retention_pp.to_numpy()-100)*((1+HORIZON[dataset]/age)**exponent-1)


def adaptation_features(frame):
    # Fixed physical scales. Temperature defines the domain and is excluded from the input.
    return np.column_stack((np.ones(len(frame)),(frame.origin_retention_pp.to_numpy()-99)/2,
                            (frame.storage_soc_pct.to_numpy()-50)/50,
                            (frame.origin_age_days.to_numpy()-42)/10))


def anchored(x,y,prior,strength=4.):
    return np.linalg.solve(x.T@x+strength*np.eye(x.shape[1]), x.T@y+strength*prior)
