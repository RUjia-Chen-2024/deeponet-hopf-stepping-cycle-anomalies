"""Generate the noise-free benchmark from its mathematical parameters."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from synthetic_split import trajectory


def benchmark():
    t=np.arange(201)*.01
    increments=np.zeros((400,1,2),dtype=np.float32)
    z=trajectory([.9,0],-.85,1.,0.,increments)[0]
    r=np.linalg.norm(z.astype(float),axis=1)
    r[0]=.9
    ref=solve_ivp(lambda t,r:r*(1-r*r)*(-.85+r*r),(0.,2.),[.9],
                  t_eval=t,method="DOP853",rtol=2e-13,atol=1e-15).y[0]
    return pd.DataFrame(dict(time_s=t,split_5ms_radius=r,reference_radius=ref,signed_radius_error=r-ref))
