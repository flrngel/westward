"""Optical evidence for a bounded, additional following choice. No simulated scene input."""
import numpy as np
from .corridor_forest import H,predict_forest
from .cruise import following_target

EXTRA=(1.3,2.6)

def proposals(raw,close,wheel,limit):
    raw,close,wheel,limit=np.broadcast_arrays(raw,close,wheel,limit)
    old=np.maximum(0.,wheel-close)
    gap=np.maximum(0.,raw-.25)
    rates=old[...,None]+np.array(EXTRA)
    f=np.vectorize(following_target,otypes=[float])
    speed=f(limit[...,None],wheel[...,None],rates,gap[...,None])
    baseline=f(limit,wheel,old,raw)
    return gap,rates,speed-baseline[...,None]


def design(x,raw,close,wheel,limit):
    gap,rates,gain=proposals(raw,close,wheel,limit)
    new=np.broadcast_to(x[...,None,:],(*rates.shape,x.shape[-1]))
    return np.concatenate((new,np.stack(np.broadcast_arrays(gap[...,None],wheel[...,None],rates,gain),axis=-1)),axis=-1)


def probabilities(designs,model):
    preds=np.stack([predict_forest(designs,model,"fold"+str(i)) for i in range(4)],axis=-1)
    return 1./(1.+np.exp(-np.clip(preds,-30.,30.)))
