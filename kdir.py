"""Direction of K(x, y) on the real basin, from K o P = M o K.

Iterate P until the point is within tol of 0; then K(x, y) is M^{-n}
of it to relative accuracy about tol.  M^{-1} = (2y, 2x) is a multiple
of the swap, so only the parity of n matters for the direction.
"""
import numpy as np
def K_dir(X, Y, tol=1e-8, maxit=3000):
    """Unit vector of K(x, y); nan outside the basin."""
    x=X.astype(float).copy(); y=Y.astype(float).copy()
    par=np.zeros(x.shape,int); done=np.zeros(x.shape,bool)
    vx=np.full(x.shape,np.nan); vy=np.full(x.shape,np.nan)
    with np.errstate(all='ignore'):
        for n in range(1,maxit+1):
            x,y=x*x+y/2,x/2
            small=(~done)&(np.abs(x)+np.abs(y)<tol)
            if n%2: vx[small],vy[small]=y[small],x[small]
            else: vx[small],vy[small]=x[small],y[small]
            done|=small
            esc=~(np.abs(x)<1e8); x[esc|done]=0; y[esc|done]=0
            if (done|esc).all(): break
    with np.errstate(invalid='ignore'):
        r = np.hypot(vx, vy)
        return vx/r, vy/r
