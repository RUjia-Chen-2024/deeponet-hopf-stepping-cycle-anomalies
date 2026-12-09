"""Final parameter operator with a 5-ms split-integrator public forward method."""
import numpy as np
import torch
from torch import nn


class ParameterHopfDeepONet(nn.Module):
    """DeepONet predicts parameter functions; all future states come from the SDE.

    Parameters are held constant within each output interval. There is no neural
    additive drift, direct future-state head or future initial-state adjustment.
    """
    def __init__(self,history,horizon,dt,observation_aggregation="endpoint"):
        super().__init__()
        self.horizon,self.dt=horizon,dt
        self.observation_aggregation=observation_aggregation
        self.encoder=nn.Sequential(nn.Linear(history*2,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh())
        self.initial=nn.Linear(64,2)
        self.param_head=nn.Linear(64,3)
        self.branch=nn.Linear(64,3*32)
        self.trunk=nn.Sequential(nn.Linear(1,32),nn.Tanh(),nn.Linear(32,3*32))
        self.decoder=nn.Linear(2,2)
        self.observation_log_std=nn.Parameter(torch.full((2,),-1.))
        self.register_buffer('tau',torch.arange(1,horizon+1).float()[:,None]/horizon)

    @staticmethod
    def physical_parameters(logits):
        beta=-.98+.96*torch.sigmoid(logits[...,0])
        frequency=.1+2.9*torch.sigmoid(logits[...,1])
        sigma=.01+.39*torch.sigmoid(logits[...,2])
        return torch.stack((beta,frequency,sigma),-1)

    @staticmethod
    def drift(z,beta,frequency):
        r2=z.square().sum(-1,keepdim=True)
        radial=beta+(1-beta)*r2-r2.square()
        rotation=torch.stack((-z[...,1],z[...,0]),-1)
        return radial*z+2*np.pi*frequency*rotation

    def forward(self, x, draws=1, return_fine=False):
        from split_autograd import model_forward
        return model_forward(self, x, draws, return_fine)


def make_model(args, dt):
    if args.architecture != "parameters":
        raise ValueError("This release requires a parameter-function checkpoint")
    return ParameterHopfDeepONet(args.history, args.horizon, dt, args.observation_aggregation)


def threshold_warnings(times,risks,threshold=.80,confirm=2,dt=.05):
    """Confirm after consecutive strict exceedances; re-arm after a low risk or an observation gap."""
    streak=0;active=False;last_time=None;flags=[]
    for time,risk in zip(times,risks):
        if last_time is not None and time-last_time>1.5*dt:
            streak=0;active=False
        above=risk>threshold
        streak=streak+1 if above else 0
        if not above:active=False
        issued=streak>=confirm and not active
        if issued:active=True
        flags.append(int(issued));last_time=time
    return flags
