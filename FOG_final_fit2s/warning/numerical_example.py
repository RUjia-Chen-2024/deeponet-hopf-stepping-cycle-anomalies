"""Check the deterministic radial counterexample against a high-accuracy ODE solution."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rollout'))
from replay import native,kernel


def main():
    beta=-.85;r0=.9;frequency=1.;omega=2*np.pi*frequency;end=2.
    reference=solve_ivp(lambda t,r:r*(1-r*r)*(beta+r*r),(0.,end),[r0],method='DOP853',
                        atol=1e-15,rtol=2e-13).y[0,-1]
    rows=[]
    for dt in (.01,.005,.0025,.00125,.0001):
        z=np.array([r0,0.]);phase=0.
        for _ in range(round(end/dt)):
            rr=z@z
            drift=z*(1-rr)*(beta+rr)+omega*np.array([-z[1],z[0]])
            q=z+dt*drift/(1+dt*np.linalg.norm(drift))
            phase+=np.arctan2(z[0]*q[1]-z[1]*q[0],z@q);z=q
        rows.append(dict(method='A13 tamed Euler',step_s=dt,r_2s=np.linalg.norm(z),phase_advance_rad=phase))
    for dt in (.005,.0025,.00125):
        steps=round(end/dt)
        path=native(kernel(),np.array([r0,0.]),np.tile([beta,frequency,0.],(steps//10,1)),np.zeros((1,steps,2),dtype='f'),dt)[0]
        phase=np.unwrap(np.arctan2(np.r_[0.,path[:,1]],np.r_[r0,path[:,0]]))[-1]
        rows.append(dict(method='Deployed split solver (float32)',step_s=dt,r_2s=np.linalg.norm(path[-1].astype(float)),phase_advance_rad=phase))
    rows.append(dict(method='Continuous radial ODE (DOP853)',step_s=np.nan,r_2s=reference,phase_advance_rad=omega*end))
    table=pd.DataFrame(rows)
    table['radius_error']=table.r_2s-reference;table['phase_error_rad']=table.phase_advance_rad-omega*end
    table=table.assign(initial_radius=r0,beta=beta,frequency_hz=frequency,sigma=0.)
    out=HERE/'results';out.mkdir(exist_ok=True)
    table.to_csv(out/'deterministic_radius_example.csv',index=False)
    assert table.loc[0,'r_2s']>1 and reference<r0 and np.max(abs(table[table.method.str.startswith('Deployed')].radius_error))<2e-4

if __name__=='__main__':main()
