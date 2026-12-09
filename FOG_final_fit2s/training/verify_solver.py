"""Compare native analytical adjoints with an independent float64 autograd path."""
import json
import math
from pathlib import Path
import torch
from train import build
build("bistable")
from split_autograd import split_paths


def flow(z,beta,f,h):
    r=z.norm(dim=-1)
    def drift(v):return v*(1-v.square())*(beta+v.square())
    k=drift(r);l=drift(r+h*k/2);m=drift(r+h*l/2);n=drift(r+h*m)
    R=r+h/6*(k+2*l+2*m+n)
    angle=2*math.pi*f*h
    c,s=angle.cos(),angle.sin()
    x,y=z.unbind(-1)
    return (R/r).unsqueeze(-1)*torch.stack((c*x-s*y,s*x+c*y),-1)


def reference(z0,p,noise,h):
    z=z0[:,None].expand(-1,noise.shape[2],-1)
    samples=[]
    for j,w in enumerate(noise):
        b,f,sg=p[:,j//10,None,:].unbind(-1)
        z=flow(flow(z,b,f,h/2)+sg[...,None]*w,b,f,h/2)
        if j%2:samples.append(z)
    return torch.stack(samples,dim=2)


def main():
    torch.manual_seed(32)
    torch.set_num_threads(1)
    b,m,k=3,4,6
    z=torch.randn(b,2).mul(.5).requires_grad_()
    p=torch.rand(b,k,3)
    p[:,:,0]=-.02-.96*p[:,:,0]
    p[:,:,1]=.1+2.9*p[:,:,1]
    p[:,:,2]=.01+.39*p[:,:,2]
    p.requires_grad_()
    noise=torch.randn(k*10,b,m,2)*math.sqrt(.005)
    output=split_paths(z,p,noise)
    zref=z.detach().double().requires_grad_()
    pref=p.detach().double().requires_grad_()
    exact=reference(zref,pref,noise.double(),.005)
    u=torch.randn_like(output)
    dz,dp=torch.autograd.grad((u*output).sum(),(z,p))
    rz,rp=torch.autograd.grad((u*exact).sum(),(zref,pref))
    errors={}
    for name,x,y in [('trajectory',output,exact),('z0',dz,rz),('beta',dp[:,:,0],rp[:,:,0]),
                     ('frequency',dp[:,:,1],rp[:,:,1]),('sigma',dp[:,:,2],rp[:,:,2])]:
        torch.testing.assert_close(x.double(),y,atol=4e-5,rtol=3e-5)
        errors[name]=float((x.double()-y).abs().max())
    # Full deterministic unit circle and reviewer example, 2 s.
    init=torch.tensor([[1.,0.],[.9,0.]])
    co=torch.tensor([-.85,1.,0.]).expand(2,40,3).contiguous()
    result=split_paths(init,co,torch.zeros(400,2,1,2))[:,0,-1]
    torch.testing.assert_close(result[:,0],torch.tensor([1.,.879246477]),rtol=0,atol=2e-5)
    torch.testing.assert_close(result[:,1],torch.zeros(2),rtol=0,atol=2e-5)
    errors['r2_fixed_example']=float(result[1].norm())
    print(json.dumps(errors,indent=2))
    (Path(__file__).resolve().parents[1]/'provenance/solver_validation.json').write_text(json.dumps(errors,indent=2))


if __name__=='__main__':
    main()
