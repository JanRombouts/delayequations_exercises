import numpy as np



# naive implementation of Chebyshev differentiation matrix as in Trefethen's book
def cheb(N):
    x = np.cos(np.pi*np.linspace(0, N, N+1)/N)
    D = np.zeros((N+1, N+1))
    for i in range(N+1):
        for j in range(N+1):
            if i==j:
                if i==0:
                    D[i,j] = (2*N**2+1)/6
                elif i==N:
                    D[i,j] = -(2*N**2+1)/6
                else:
                    D[i,j] = -x[j]/2/(1-x[j]**2)
            else:
                ci = 1
                if i==0 or i==N:
                    ci=2
                cj = 1
                if j==0 or j==N:
                    cj=2
                D[i,j] = ci/cj * (-1)**(i+j)/(x[i]-x[j])
    return D, x



class DDESolver(object):

    def __init__(self, **params):
        self.F = params['F'] ### function that takes three arguments. time, the current and delayed variables
        self.n = params['n'] ### dimension (i.e. number of variables)
        self.tau = params['tau'] ### delay

    def solve(self, T, dt, init_function):
        """ Solves the delay equation by timestepping. T is total time, dt is timestep, init_function should take time as argument
        and return a scalar/vector (dimension n). """
        ## set up the object that will contain the values of the variables
        steps = int(T/dt)
        steps_history = int(self.tau/dt)
        XX = np.zeros((steps + steps_history, self.n )) # each row is a timestep, first rows are the interval [-tau, 0]

        ## fill up with history
        t = -self.tau
        for i in range(steps_history):
            XX[i, :] = init_function(t)
            t+=dt
        #### now timestep (Heun method, not the best)
        for i in range(steps):
            t=i*dt
            u = XX[i+steps_history-1]
            u_delayed = XX[i + steps_history -1 - int(self.tau/dt)]

            k1 = self.F(t, u, u_delayed)
            u_new1 = u + dt*k1
            u_delayed1 = XX[i + steps_history - int(self.tau/dt)]

            k2 = self.F(t+dt, u_new1, u_delayed1)


            XX[i+steps_history] = u  + dt/2*(k1+k2)

        self.XX = XX
        self.tt = np.arange(XX.shape[0])*dt - self.tau

    def solve_spectral(self, T, dt, init_function, M=20):
        """ More accurate method based on a Chebyshev collocation method.
        M+1 is the number of collocation points. """

        Dc,xc =cheb(M)
        xc = (xc-1)*self.tau/2
        Dc *= 2/self.tau

        steps = int(T/dt)

        YY = np.zeros((steps, M+1, self.n))

        YY[0,:,:] = init_function(xc) ### initial values at collocation points

        ## define function for easier timestepping
        ## y is a M times n matrix.
        def dydt(t, y):
            dy = Dc@y
            dy[0,:]=self.F(t, y[0],y[-1])
            return dy
        
        def step(t,y):
            """ Runge-Kutta fourth order"""
            k1 = dydt(t,y)
            k2 = dydt(t+0.5*dt,y + k1*dt/2)
            k3 = dydt(t+0.5*dt,y+k2*0.5*dt)
            k4 = dydt(t+dt, y+k3*dt)
            return y + dt/6*(k1+2*k2 + 2*k3 + k4)

        #### now do the timestepping
        t=0
        for i in range(1,steps):
            ynew = step(t, YY[i-1,:,:])
            YY[i,:,:] = ynew
            t += dt

        self.YY=YY
        self.XX = YY[:,0,:] ### only the time=t points.
        self.tt = np.arange(YY.shape[0])*dt