import numpy as np
from scipy.signal import detrend
from sklearn.linear_model import LogisticRegression
from history_window import network_histories,history_specification
E=1e-9
def ews(raw,t,fit_stop,ids,refs):
    # 23 block means of both forces give the same history duration as the network.
    windows=network_histories(None,raw,ids,5,np.zeros(2),np.ones(2),history_specification(raw[:,0],5,history_cycles=1.))
    force_diff=np.abs(windows[:,:,0].astype(float)-windows[:,:,1])
    y=detrend(force_diff,axis=1,type='linear')
    var=y.var(axis=1,ddof=1)
    power=np.sum(y*y,axis=1)
    ac=np.divide((y[:,1:]*y[:,:-1]).sum(1),power,out=np.zeros(len(y)),where=power>1e-12)
    times=t[ids]
    normal=~((times[:,None]>=refs[:,0]-E)&(times[:,None]<=refs[:,1]+E)).any(1)
    fit=normal & (times+2<=t[fit_stop-1]+E)
    lab=((refs[:,0]-times[:,None]>E)&(refs[:,0]-times[:,None]<=2+E)).any(1)
    assert fit.any()
    models={}
    params=[]
    for feature,v in [('Variance',var),('AC1',ac)]:
        center=v[fit].mean()
        scale=v[fit].std()
        scale=scale if scale>1e-12 else 1.
        z=(v-center)/scale
        if np.unique(lab[fit]).size==1:
            constant=(lab[fit].sum()+.5)/(fit.sum()+1)
            intercept,slope=np.log(constant/(1-constant)),0.
            risk=np.full(len(v),constant)
        else:
            model=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000,tol=1e-9)
            model.fit(z[fit,None],lab[fit])
            risk=model.predict_proba(z[:,None])[:,1]
            intercept,slope=model.intercept_[0],model.coef_[0,0]
        models[feature]=risk
        params.append(dict(method=feature,fitting_examples=int(fit.sum()),positive_fitting_examples=int(lab[fit].sum()),
                           fit_stop_s=t[fit_stop-1],mean_feature=center,scale_feature=scale,intercept=intercept,slope=slope))
    return models,params


