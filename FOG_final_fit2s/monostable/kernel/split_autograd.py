"""Differentiable CPU split solver shared by training and held-out replay."""
import ctypes
import math
from pathlib import Path
import torch

_lib=ctypes.CDLL(str(Path(__file__).with_name('libsplit.so')))
for name,nptr in [('forward_split',5),('backward_split',6)]:
    fn=getattr(_lib,name)
    fn.argtypes=[ctypes.c_int]*3+[ctypes.c_float]+[ctypes.c_void_p]*nptr
    fn.restype=None


class _Paths(torch.autograd.Function):
    @staticmethod
    def forward(ctx,z0,curve,dw,h,save):
        b,m,steps,_=dw.shape
        k=curve.shape[1]
        assert steps==10*k and 0<h<.005001 and z0.shape==(b,2) and curve.shape==(b,k,3)
        assert all(t.device.type=='cpu' and t.dtype==torch.float32 and t.is_contiguous() for t in (z0,curve,dw))
        out=z0.new_empty(b,m,steps//2,2)
        aux=z0.new_empty(b,m,steps,4) if save else None
        _lib.forward_split(b,m,k,h,z0.data_ptr(),curve.data_ptr(),dw.data_ptr(),out.data_ptr(),aux.data_ptr() if save else None)
        if save:
            ctx.save_for_backward(curve,dw,aux)
            ctx.h=h
        return out

    @staticmethod
    def backward(ctx,g):
        curve,dw,aux=ctx.saved_tensors
        b,m,_,_=dw.shape
        k=curve.shape[1]
        gz=curve.new_empty(b,m,2)
        gc=curve.new_empty(b,m,k,3)
        g=g.contiguous()
        _lib.backward_split(b,m,k,ctx.h,curve.data_ptr(),dw.data_ptr(),aux.data_ptr(),g.data_ptr(),gz.data_ptr(),gc.data_ptr())
        return gz.sum(1),gc.sum(1),None,None,None


def split_paths(z0,curve,brownian,dt=.005):
    """Use given ΔW[time,batch,draw,xy] (already scaled), emit [batch,draw,100Hz,xy]."""
    dw=brownian.permute(1,2,0,3).contiguous()
    save=torch.is_grad_enabled() and (z0.requires_grad or curve.requires_grad)
    return _Paths.apply(z0.contiguous(),curve.contiguous(),dw,float(dt),save)


def model_forward(self,x,draws=1,return_fine=False):
    h=self.encoder(x.flatten(1))
    b=len(x)
    z0=1.5*torch.tanh(self.initial(h))
    p0=self.param_head(h)
    branch=self.branch(h).reshape(b,3,32)
    trunk=self.trunk(self.tau).reshape(self.horizon,3,32)
    delta=torch.einsum('bcp,tcp->btc',branch,trunk)/math.sqrt(32.)
    logits=p0[:,None,:]+self.tau[None,:,:]*delta
    curve=self.physical_parameters(logits)
    ds=self.dt/10
    assert abs(ds-.005)<1e-8
    dw=torch.randn(10*self.horizon,b,draws,2,dtype=x.dtype,device=x.device)*math.sqrt(ds)
    fine=split_paths(z0,curve,dw,ds)
    latent=fine[:,:,4::5]
    full_logits=torch.cat((p0[:,None,:],logits),1)
    smooth=((full_logits[:,1:]-full_logits[:,:-1])*self.horizon).square().mean()
    result=dict(joint=self.decoder(latent),latent=latent,reconstruction=self.decoder(z0),
                params=curve,current_params=self.physical_parameters(p0),parameter_smoothness=smooth)
    if return_fine or self.observation_aggregation=='block_mean':
        decoded=self.decoder(fine)
        if self.observation_aggregation=='block_mean':
            result['joint']=decoded.reshape(b,draws,self.horizon,5,2).mean(3)
        if return_fine:
            result.update(fine_joint=decoded,fine_dt=ds*2)
    return result
