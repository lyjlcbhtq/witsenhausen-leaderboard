"""Coupled stationarity and adaptive projection for k=0.20, sigma=5.

No external controller data is read. The initial levels are an analytic
staircase. Both the switch locations and all quadrature values move.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.polynomial import Legendre
from scipy.linalg import solve
from scipy.optimize import minimize

C=1/np.sqrt(2*np.pi)
def phi(x): return C*np.exp(-.5*x*x)
K=.2**2

def init(cells=13,n=18):
    q=np.arange(cells)-(cells-1)/2
    f=lambda z: 6.56*z+.026*z**3-.000101*z**5
    t=f(q[:-1]+.5)
    x=mesh(t,n)[0]
    return t,f(q)[:,None]*.965+x*.035

def mesh(t,n):
    z,w=leggauss(n)
    z=np.r_[z,-1.,1.]
    lo=np.r_[-44,t][:,None]
    hi=np.r_[t,44][:,None]
    x=(lo*(1-z)+hi*(1+z))*.5
    return x,np.r_[w,0.,0.]*(hi-lo)/2*phi(x*.2)*.2,z

def calc(t,a,h=.065,detail=False):
    cells,m=a.shape
    x,p,z=mesh(t,m-2)
    x,p,a=x.ravel(),p.ravel(),a.ravel()
    # The extreme tail beyond the last level has no resolvable mass.
    reach=int(np.ceil((max(abs(a))+13)/h))
    y=np.arange(-reach,reach+1)*h
    u=y[None,:]-a[:,None]
    G=phi(u)*h
    M=p@G
    g=(p*a)@G/M
    d=a[:,None]-g[None,:]
    R=K*(a-x)**2+np.sum(G*d*d,1)
    cost=p@R
    R1=2*K*(a-x)+np.sum(G*d*(u*d+2),1)
    R2=2*K+np.sum(G*((u*u-1)*d*d+4*u*d+2),1)
    if detail: return cost,R1.reshape(cells,m),R2.reshape(cells,m),g,y
    # R1 is d/da of the cost at each x under fixed g. At a jump t, the costs tie.
    left=np.arange(cells-1)*m+m-1
    right=left+(m-1)
    H=G*(1+u*d)
    J=G[left]*d[left]-G[right]*d[right]
    B=np.vstack([H,J])
    f=np.r_[R1,R[left]-R[right]]
    v=np.r_[R2,2*K*(a[right]-a[left])]
    # Schur complement of the positive pointwise curvature after updating g.
    # Moving an x quadrature node also moves its evaluation point along the cell.
    weights=np.r_[p,phi(t*.2)*.2]
    matrix=np.diag(v)-2*(B/M)@B.T*weights
    delta=solve(matrix,-f,check_finite=False)
    dt=delta[len(a):]
    dx=(np.r_[0.,dt][:,None]*(1-z)+np.r_[dt,0.][:,None]*(1+z))*.5
    da=delta[:len(a)]+(2*K/R2)*dx.ravel()
    return cost,dt,da.reshape(cells,m),f,v,matrix

def improve(t,a,h=.065,limit=12,verbose=True,symmetric=True):
    for i in range(limit):
        cost,dt,da,f,v,M=calc(t,a,h)
        dm=max(abs(dt).max(),abs(da).max())
        if verbose: print('  step %d J=%.15f resid=%.2g move=%.2g mincurv=%.4g'%(i,cost,max(abs(f)),dm,min(v)),flush=True)
        if dm<1e-11 or max(abs(f))<1e-12: break
        alpha=min(1,.46/max(dm,1e-10))
        t=t+dt*alpha; a=a+da*alpha
        if symmetric:
            t=(t-t[::-1])*.5
            a[:,:-2]=(a[:,:-2]-a[::-1,-3::-1])*.5
            a[:,-2:]=(a[:,-2:]-a[::-1,-1:-3:-1])*.5
    return t,a

def solve_branches():
    t,a=improve(*init(),h=.075,limit=17,verbose=False)
    cost,res,r2,g,y=calc(t,a,.046,True)
    if abs(res).max()>2e-9 or r2.min()<1:raise ArithmeticError("stationarity")
    print("continuous reference",cost,"max gradient",abs(res).max())
    grid=mesh(t,a.shape[1]-2)[0]
    for i in range(len(t)//2,len(a)):
        x=grid[i,:-2]
        lo,hi=grid[i,-2:]
        f=Legendre.fit(x,a[i,:-2],len(x)-1,domain=[lo,hi])
        curv=Legendre.fit(x,r2[i,:-2],len(x)-1,domain=[lo,hi])
        lo=max(lo,0.)
        u=np.linspace(lo,hi,3001)
        dens=(phi(u/5)*curv(u)*(f.deriv(2)(u)**2+1.e-21))**.2
        accum=np.r_[0,np.cumsum((dens[:-1]+dens[1:])*np.diff(u)/2)]
        yield f,curv,u,accum

def assign(branches,budget):
    # Marginal decrease in the integrated quartic mesh error.
    weights=np.array([x[-1][-1]**5 for x in branches])
    m=np.ones(len(weights),dtype=int)
    for _ in range(budget-len(m)):
        m[np.argmax(weights*(m.astype(float)**-4-(m+1.).astype(float)**-4))]+=1
    return m

def project(branch,count):
    f,curv,grid,cdf=branch
    edges=np.interp(np.linspace(0,cdf[-1],count+1),cdf,grid)
    z,w=leggauss(12)
    def regression(edges):
        mid=(edges[:-1]+edges[1:])*.5
        rad=np.diff(edges)*.5
        x=mid[:,None]+rad[:,None]*z
        y=f(x)
        mass=w*phi(x*.2)*curv(x)
        probs=mass/mass.sum(1)[:,None]
        ex=(x*probs).sum(1)
        ey=(y*probs).sum(1)
        if edges[0]==0:ex[0]=ey[0]=0.
        dx=x-ex[:,None]
        d=((y-ey[:,None])*dx*probs).sum(1)/(dx**2*probs).sum(1)
        c=ey-ex*d
        err=(y-ey[:,None])-dx*d[:,None]
        value=np.sum(rad[:,None]*mass*err**2)
        return value,c,d
    if count>=2:
        def loss(h):
            points=np.r_[edges[0],h,edges[-1]]
            value,c,d=regression(points)
            # Envelope gradient. The affine coefficients have zero derivative
            # contribution at the per-bin least-squares solution.
            e=f(h)
            l=c[:-1]+h*d[:-1]-e
            r=c[1:]+h*d[1:]-e
            grad=(l*l-r*r)*phi(h*.2)*curv(h)
            return value*1.e15,grad*1.e15
        mid=(edges[1:]+edges[:-1])/2
        res=minimize(loss,edges[1:-1],method='L-BFGS-B',jac=True,
           bounds=list(zip(mid[:-1],mid[1:])),options={'maxiter':70,'ftol':2e-11,'gtol':1e-6})
        if res.fun<loss(edges[1:-1])[0]:edges[1:-1]=res.x
    value,c,d=regression(edges)
    assert np.all(np.diff(edges)>0)
    return edges[:-1],c,d

def make(branches,budget):
    m=assign(branches,budget)
    x,c,d=map(np.concatenate,zip(*(project(b,int(k)) for b,k in zip(branches,m))))
    print('allocation',m)
    return dict(type='odd_piecewise_affine',breakpoints=x[1:].tolist(),intercepts=c.tolist(),slopes=d.tolist())

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--budget',type=int,default=78)
    p.add_argument('--out',type=Path)
    opt=p.parse_args()
    doc=make(list(solve_branches()),opt.budget)
    if opt.out:
        opt.out.write_text(json.dumps(doc,indent=1,allow_nan=False)+'\n',encoding='utf8',newline='\n')
if __name__=='__main__':main()
