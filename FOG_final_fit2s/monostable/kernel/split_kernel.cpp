// Split drift / Cartesian kick / drift. The scale representation of radial
// RK4 below has a smooth derivative even at the origin. Input layout is
// path-major; each pair of solver steps produces one 100-Hz state.
#include <cmath>
#include <vector>

struct Dual {
    float v, du, db;
};
static inline Dual slope(Dual s, float u, float b) {
    // r = r_initial*s and q = r^2.  With kappa=1 the monostable
    // radial drift is r*(1+b)*(1-q); its derivative in q is -(1+b).
    float q=u*s.v*s.v, a=(1+b)*(1-q);
    float aq=-(1+b), ds=a+2*q*aq;
    return {s.v*a,ds*s.du+s.v*s.v*s.v*aq,ds*s.db+s.v*(1-q)};
}
static inline Dual stage(Dual k, float h) {
    return {1+h*k.v,h*k.du,h*k.db};
}
static inline Dual scale(float u,float b,float h) {
    Dual k1=slope({1,0,0},u,b),k2=slope(stage(k1,h/2),u,b);
    Dual k3=slope(stage(k2,h/2),u,b), k4=slope(stage(k3,h),u,b);
    return {1+h/6*(k1.v+2*k2.v+2*k3.v+k4.v),
            h/6*(k1.du+2*k2.du+2*k3.du+k4.du),
            h/6*(k1.db+2*k2.db+2*k3.db+k4.db)};
}
static inline void half(float &x,float &y,float b,float h,float c,float s) {
    float k=scale(x*x+y*y,b,h).v;
    float rx=c*x-s*y,ry=s*x+c*y;
    x=k*rx; y=k*ry;
}
static inline void reverse_half(float x,float y,float b,float h,float c,float s,
                                float &gx,float &gy,float &gb,float &gf) {
    Dual k=scale(x*x+y*y,b,h);
    float rx=c*x-s*y, ry=s*x+c*y;
    float dr=gx*rx+gy*ry;
    gb+=dr*k.db;
    gf+=(gy*rx-gx*ry)*k.v*(6.283185307179586f*h);
    float ux=k.v*(gx*c+gy*s)+2*x*k.du*dr;
    float uy=k.v*(-gx*s+gy*c)+2*y*k.du*dr;
    gx=ux;gy=uy;
}
extern "C" void forward_split(int B,int M,int K,float dt,const float *init,
    const float *co,const float *dw,float *out,float *saved){
    const int S=10*K;
    #pragma omp parallel for num_threads(2) schedule(static)
    for(int path=0;path<B*M;path++){
        int i=path/M;
        float x=init[2*i],y=init[2*i+1];
        for(int k=0;k<K;k++){
            const float *p=co+(i*K+k)*3;
            float angle=p[1]*3.141592653589793f*dt,c=std::cos(angle),s=std::sin(angle);
            for(int j=0;j<10;j++){
                int step=k*10+j;
                size_t pos=(size_t)path*S+step;
                if(saved){saved[4*pos]=x;saved[4*pos+1]=y;}
                half(x,y,p[0],dt/2,c,s);
                x+=p[2]*dw[2*pos];y+=p[2]*dw[2*pos+1];
                if(saved){saved[4*pos+2]=x;saved[4*pos+3]=y;}
                half(x,y,p[0],dt/2,c,s);
                if(step%2==1){out[2*(pos/2)]=x;out[2*(pos/2)+1]=y;}
            }
        }
    }
}
extern "C" void backward_split(int B,int M,int K,float dt,const float *co,
    const float *dw,const float *saved,const float *grad,float *dz,float *dc) {
    const int S=10*K;
    #pragma omp parallel for num_threads(2) schedule(static)
    for(int path=0;path<B*M;path++){
        float gx=0,gy=0;
        for(int k=K-1;k>=0;k--){
            const float *p=co+((path/M)*K+k)*3;
            float angle=p[1]*3.141592653589793f*dt,c=std::cos(angle),s=std::sin(angle);
            float gb=0,gf=0,gs=0;
            for(int j=9;j>=0;j--){
                int step=10*k+j;
                size_t pos=(size_t)path*S+step;
                if(step%2==1){gx+=grad[2*(pos/2)];gy+=grad[2*(pos/2)+1];}
                reverse_half(saved[4*pos+2],saved[4*pos+3],p[0],dt/2,c,s,gx,gy,gb,gf);
                gs+=gx*dw[2*pos]+gy*dw[2*pos+1];
                reverse_half(saved[4*pos],saved[4*pos+1],p[0],dt/2,c,s,gx,gy,gb,gf);
            }
            float *g=dc+(path*K+k)*3;
            g[0]=gb;g[1]=gf;g[2]=gs;
        }
        dz[path*2]=gx;dz[path*2+1]=gy;
    }
}
