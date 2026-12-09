"""Reference translation of the frozen-parameter C++ forward step for synthetic figures."""
import numpy as np


def half_step(x, y, beta, dt, c, s):
    u = x*x+y*y
    def slope(v):
        q=u*v*v
        return v*((1-q)*(q+beta))
    h=dt/np.float32(2)
    k1=slope(np.float32(1))
    k2=slope(1+h/2*k1)
    k3=slope(1+h/2*k2)
    k4=slope(1+h*k3)
    k=1+h/6*(k1+2*k2+2*k3+k4)
    return k*(c*x-s*y),k*(s*x+c*y)


def trajectory(initial, beta, frequency, sigma, increments):
    """increments: (steps, paths, 2), pre-scaled standard Brownian increments."""
    dt=np.float32(.005)
    angle=np.float32(frequency)*np.float32(np.pi)*dt
    c,s=np.cos(angle),np.sin(angle)
    steps,paths,_=increments.shape
    z=np.empty((paths,steps//2+1,2),dtype=np.float32)
    z[:,0]=initial
    x,y=z[:,0,0].copy(),z[:,0,1].copy()
    for j,dw in enumerate(increments):
        x,y=half_step(x,y,np.float32(beta),dt,c,s)
        x,y=x+sigma*dw[:,0],y+sigma*dw[:,1]
        x,y=half_step(x,y,np.float32(beta),dt,c,s)
        if j%2:
            z[:,(j+1)//2,0]=x
            z[:,(j+1)//2,1]=y
    return z
