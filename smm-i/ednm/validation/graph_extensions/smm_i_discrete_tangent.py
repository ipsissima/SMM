"""SMM-I discrete implicit tangent of the pinned EDNM residual.
The forward trajectories are produced by the unchanged graph-patched solver.
This module reconstructs its residual, including source-edge volume convention,
the extracellular volume constraint, and the source's current-state dendritic
membrane fluxes. Only the 12-weight closed-path rival is differentiated.
Complex-step evaluates derivatives on the smooth local branch; nonsmooth
gating thresholds are explicitly monitored. No global optimality claim.
"""
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu
from types import SimpleNamespace
from ednm_graph_adapter import correction
from ednm import solver

H = 1e-20

def cmin(a, b):
    return np.where(np.real(a) <= b, a, b)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

class DiscreteTangent:
    def __init__(self, model, dt, span, source, rate=30.):
        self.model = model
        names = """N_units N_unknowns_unit N_unknowns_tot jc_s jc_d
          jphi_s jphi_d jalpha_s jalpha_d gamma_m C_m F psi R T dxl dxu
          theta D upsilon lambdas z a_s a_d delta_p_s delta_p_d eta_m
          g_Na_leak_n g_K_leak_n g_Cl_leak_n g_Na g_DR g_Ca g_AHP g_C
          g_Na_leak_g g_K_IR g_Cl_leak_g tau_z rho_n rho_g Na_threshold
          K_threshold U_kcc2 U_nkcc1 U_Cadec bCa_sn bCa_dn bK_se bE_K_sg"""
        self.m = m = SimpleNamespace(**{k:getattr(model,k) for k in names.split()})
        assert model.synapses == 0 and model.bc == 0
        self.n = n = m.N_units
        self.d = d = m.N_unknowns_tot
        self.stride = s = m.N_unknowns_unit
        assert n == 7 and s == 34 and d == n*s
        self.dt = dt
        self.span = np.asarray(span)
        self.source = source
        self.rate = rate
        off = s*np.arange(n)
        self.ai = np.stack([m.jalpha_s,m.jalpha_d])[...,None]+off
        self.ci = np.stack([m.jc_s,m.jc_d])[...,None]+off
        self.pi = np.stack([m.jphi_s,m.jphi_d])[...,None]+off
        assert sorted(np.r_[self.ai.ravel(),self.ci.ravel(),self.pi.ravel()].tolist()) == list(range(d))
        self.imm = np.stack([m.a_s,m.a_d])
        self.pressure = np.stack([m.delta_p_s,m.delta_p_d])
        # A column for a node can affect only its own node and its immediate
        # neighbours. Three colours therefore recover the full current Jacobian.
        self.seeds = np.zeros((3*s,d))
        self.blocks = []
        for node in range(n):
            cols = s*node+np.arange(s)
            colors = 3*np.arange(s)+node%3
            self.seeds[colors,cols] = 1
            rows = np.arange(s*max(0,node-1),s*min(n,node+2))
            self.blocks.append((rows,cols,colors))
        self.max_residual_difference = 0.
        self.max_linear_backward_error = 0.
        self.max_coloring_error = 0.
        self.kink_margin = np.full(3,np.inf)
        self.aliases=((True,True,True),(False,False,False))

    def pack(self,a,c,p):
        out = np.zeros(a.shape[:-3]+(self.d,), dtype=np.result_type(a,c,p))
        out[...,self.ai]=a
        out[...,self.ci]=c
        out[...,self.pi]=p
        return out

    def unpack(self,x):
        a=x[...,self.ai]
        return np.concatenate([a,1-a.sum(axis=-2,keepdims=True)],axis=-2),x[...,self.ci],x[...,self.pi]

    @staticmethod
    def m_inf(v):
        a=-320.*(v+46.9)/np.expm1(-(v+46.9)/4.)
        b=280.*(v+19.9)/np.expm1((v+19.9)/5.)
        return a/(a+b)

    def membrane(self,c,p,cprev,pprev,ap,gates,layer):
        m=self.m
        # In the pinned source, set_membrane_fluxes_d aliases the nominal
        # previous concentrations/volumes/potentials to the CURRENT state.
        # The caller passes those exact aliases here, not a corrected model.
        cn,ce=c[:,:,0],c[:,:,2]
        cg=c[:,:,1]
        oldn,olde,oldg=cprev[:,:,0],cprev[:,:,2],cprev[:,:,1]
        vn=p[:,0]-p[:,2]
        vg=p[:,1]-p[:,2]
        vn0=pprev[:,0]-pprev[:,2]
        vg0=pprev[:,1]-pprev[:,2]
        h,n,s,cc,q,z=np.moveaxis(gates,1,0)
        def E(k,r):
            return m.psi/m.z[k]*np.log(c[:,k,2]/(m.upsilon[k,r]*c[:,k,r]))
        pn=m.rho_n*sigmoid((oldn[:,0]-25.)/3.)*sigmoid(olde[:,1]-3.5)
        pg=m.rho_g*(oldg[:,0]**1.5/(oldg[:,0]**1.5+m.Na_threshold**1.5))*(olde[:,1]/(olde[:,1]+m.K_threshold))
        kc=m.U_kcc2*np.log(oldn[:,1]*oldn[:,2]/(olde[:,1]*olde[:,2]))
        nk=m.U_nkcc1*sigmoid(olde[:,1]-16.)*(np.log(oldn[:,1]*oldn[:,2]/(olde[:,1]*olde[:,2]))+np.log(oldn[:,0]*oldn[:,2]/(olde[:,0]*olde[:,2])))
        ca=m.U_Cadec*(oldn[:,3]-(m.bCa_sn if layer==0 else m.bCa_dn))*ap[:,0]/m.gamma_m
        if layer==0:
            gna=m.g_Na_leak_n+m.g_Na*self.m_inf(vn0)**2*h
            gk=m.g_K_leak_n+m.g_DR*n
            jca=ca
        else:
            chi=cmin((m.upsilon[3,0]*oldn[:,3]-99.8e-6)/2.5e-4,1.)
            gna=m.g_Na_leak_n
            gk=m.g_K_leak_n+m.g_AHP*q+m.g_C*cc*chi
            jca=m.g_Ca*s**2*z/(m.F*m.z[3])*(vn-E(3,0))+ca
        jnan=gna/(m.F*m.z[0])*(vn-E(0,0))+3*pn+nk-2*ca
        jkn=gk/(m.F*m.z[1])*(vn-E(1,0))-2*pn+kc+nk
        jcln=m.g_Cl_leak_n/(m.F*m.z[2])*(vn-E(2,0))+kc+2*nk
        ekg0=m.psi/m.z[1]*np.log(olde[:,1]/(m.upsilon[1,1]*oldg[:,1]))
        fac1=(1+np.exp(18.4/42.4))/(1+np.exp((vg0-ekg0+18.5)/42.5))
        fac2=(1+np.exp(-(118.6+m.bE_K_sg)/44.1))/(1+np.exp(-(118.6+vg0)/44.1))
        f=np.sqrt(olde[:,1]/m.bK_se)*fac1*fac2
        jnag=m.g_Na_leak_g/(m.F*m.z[0])*(vg-E(0,1))+3*pg
        jkg=m.g_K_IR*f/(m.F*m.z[1])*(vg-E(1,1))-2*pg
        jclg=m.g_Cl_leak_g/(m.F*m.z[2])*(vg-E(2,1))
        return np.stack([np.stack([jnan,jnag],axis=1),np.stack([jkn,jkg],axis=1),np.stack([jcln,jclg],axis=1),np.stack([jca,np.zeros_like(jca)],axis=1)],axis=1)

    def residual(self,x,prev,gates,w,t):
        m=self.m;dt=self.dt
        B=max(len(x),len(prev),len(gates),len(w))
        x=np.broadcast_to(x,(B,self.d))
        prev=np.broadcast_to(prev,(B,self.d))
        gates=np.broadcast_to(gates,(B,6,self.n))
        w=np.broadcast_to(w,(B,12))
        dtype=np.result_type(x,prev,gates,w)
        a,c,p=self.unpack(x)
        ap,cp,pp=self.unpack(prev)
        osm=(c*m.upsilon[None,None,:,:,None]).sum(axis=2)
        imm=self.imm[None]
        water=(imm[:,:,2:3]/a[:,:,2:3]-imm[:,:,:2]/a[:,:,:2]+osm[:,:,2:3]-osm[:,:,:2])*m.R*m.T
        water=(water+self.pressure[None])*m.eta_m[None,None,:,None]
        ra=-a[:,:,:2]+ap[:,:,:2]-dt*m.gamma_m*water
        rc=np.array((-a[:,:,None]*c+ap[:,:,None]*cp)/m.gamma_m,dtype=dtype)
        z=m.z[:4]
        f=m.theta[None,:]*m.D[:,None]*m.upsilon/(m.lambdas[None,:]**2*m.dxl)
        flux=f[None,:,:,None]*(c[:,0]-c[:,1]-z[None,:,None,None]/(2*m.psi)*(c[:,0]+c[:,1])*(p[:,1,None]-p[:,0,None]))
        fl=dt*ap[:,0,None]*flux/(m.dxl*m.gamma_m)
        rc[:,0]-=fl;rc[:,1]+=fl
        mem=np.stack([self.membrane(c[:,l],p[:,l],(cp if self.aliases[l][0] else c)[:,l],(pp if self.aliases[l][1] else p)[:,l],(ap if self.aliases[l][2] else a)[:,l],gates,l) for l in (0,1)],axis=1)
        rc[:,:,:,:2]-=dt*mem
        rc[:,:,:,2]+=dt*mem.sum(axis=3)
        for dom in (1,2):
            cv=c[:,:,:,dom]
            pv=p[:,:,dom]
            k=m.D*m.upsilon[:,dom]/(m.lambdas[dom]**2*m.dxu)
            fl=k[None,None,:,None]*(cv[...,:-1]-cv[...,1:]-z[None,None,:,None]/(2*m.psi)*(cv[...,:-1]+cv[...,1:])*(pv[...,1:]-pv[...,:-1])[:,:,None])
            fl=fl*dt*ap[:,:,dom,:-1][:,:,None]*w[:,None,None,6*(dom-1):6*dom]/(m.dxu*m.gamma_m)
            rc[:,:,:,dom,:-1]-=fl
            rc[:,:,:,dom,1:]+=fl
        if round(.08/dt)<=round(t/dt)<round(.28/dt):
            rc[:,0,1:3,2,self.source]+=dt*self.rate/m.gamma_m
        rp=a*(c*z[None,None,:,None,None]).sum(axis=2)+m.z[-1]*imm
        rp=np.array(rp,dtype=dtype)
        gC=m.gamma_m*m.C_m/m.F
        mp=p[:,:,:2]-p[:,:,2:3]
        rp[:,:,:2]-=gC*mp
        rp[:,:,2]+=gC*mp.sum(axis=2)
        rp[:,1,2,0]-=p[:,1,2,0]
        return self.pack(ra,rc,rp)

    def gating(self,x,old):
        m=self.m;dt=self.dt
        _,c,p=self.unpack(x)
        vs=p[:,0,0]-p[:,0,2];vd=p[:,1,0]-p[:,1,2]
        ca=c[:,1,3,0]
        ah=128*np.exp((-43-vs)/18);bh=4000*sigmoid((vs+20)/5)
        an=-16*(vs+24.9)/np.expm1(-(vs+24.9)/5);bn=250*np.exp(-(vs+40)/40)
        ass=1600*sigmoid(.072*(vd-5));bs=20*(vd+8.9)/np.expm1((vd+8.9)/5)
        ac=np.where(np.real(vd)<=-10,52.7*np.exp((vd+50)/11-(vd+53.5)/27),2000*np.exp(-(vd+53.5)/27))
        bc=np.where(np.real(vd)<=-10,2000*np.exp(-(vd+53.5)/27)-ac,0)
        aq=cmin(2e4*(m.upsilon[3,0]*ca-99.8e-6),10.)
        alpha=np.stack([ah,an,ass,ac,aq],axis=1)
        beta=np.stack([bh,bn,bs,bc,np.ones_like(aq)],axis=1)
        first=(old[:,:5]+dt*alpha)/(1+dt*alpha+dt*beta)
        last=(old[:,5]+dt/m.tau_z*sigmoid(-(vd+30)))/(1+dt/m.tau_z)
        return np.concatenate([first,last[:,None]],axis=1)

    def original_residual(self,x,prev,gates,w,t):
        m=self.model
        a,c,p=self.unpack(x)
        ap,cp,pp=self.unpack(prev)
        args=[np.ascontiguousarray(y) for y in (a[0],a[1],c[0],c[1],p[0],p[1],ap[0],ap[1],cp[0],cp[1],pp[0],pp[1],gates)]
        R=solver.residual(self.dt,m.N_units,m.dxu,m.synapses,m.bc,*args,t,np.zeros((1,self.n)),0.,1,np.zeros((2,self.n)))
        W=np.zeros((2,self.n,self.n))
        for i in range(self.n-1):
            W[0,i,i+1]=W[0,i+1,i]=w[i]
            W[1,i,i+1]=W[1,i+1,i]=w[6+i]
        for layer,label in enumerate(("soma","dendrite")):
            dr,_=correction(m,W[0],W[1],self.dt,ap[layer],c[layer],p[layer],layer=label)
            R+=dr
        if round(.08/self.dt)<=round(t/self.dt)<round(.28/self.dt):
            R[self.ci[0,1:3,2,self.source]]+=self.dt*self.rate/m.gamma_m
        return R

    def validate_binary_conventions(self,X,ss,t,w):
        # The source tree ships a precompiled AOT residual. Its precise
        # lagged-state convention must be determined from that binary rather
        # than assuming it is identical to the checked-in Python method.
        # Probe deliberately off-manifold states, with no objective data.
        import itertools
        rng=np.random.default_rng(120031+self.source)
        probes=[]
        for k in (1,len(t)//5,len(t)//2,len(t)-1):
            for delta in (0.,1e-4,1e-3):
                xx=X[k]+delta*rng.normal(size=self.d)*np.maximum(abs(X[k]),1e-3)
                pp=X[k-1]+delta*rng.normal(size=self.d)*np.maximum(abs(X[k-1]),1e-3)
                oo=ss[k-1]+delta*rng.normal(size=ss[k-1].shape)*np.maximum(abs(ss[k-1]),1e-3)
                tt=float(t[k])
                rr=self.original_residual(xx,pp,oo,w,tt)
                probes.append((xx,pp,oo,tt,rr))
        candidates=list(itertools.product((False,True),repeat=3))
        ranking=[]
        for a,b in itertools.product(candidates,repeat=2):
            self.aliases=(a,b)
            maxerr=0.
            maxratio=0.
            perrow=np.zeros(self.stride)
            for x,prev,old,t0,ref in probes:
                rr=self.residual(x[None],prev[None],old[None],w[None],t0)[0]
                er=abs(rr-ref)
                maxerr=max(maxerr,float(np.max(er)))
                maxratio=max(maxratio,float(np.max(er/(5e-12+1e-8*abs(ref)))))
                perrow=np.maximum(perrow,np.max(er.reshape(self.n,self.stride),axis=0))
            ranking.append((maxratio,maxerr,a,b,perrow.tolist()))
        ranking.sort(key=lambda a:a[0])
        import json
        print("BINARY_CONVENTION_DIAGNOSTIC",json.dumps(dict(source=self.source,top=ranking[:5])),flush=True)
        ratio,err,a,b,row=ranking[0]
        assert ratio<=1.,("No reconstruction matches pinned AOT binary; inspect local-row diagnostic",ranking[:3])
        self.aliases=(a,b)
        self.max_residual_difference=max(self.max_residual_difference,err)
        self.binary_convention_diagnostic=dict(aliases=[list(a),list(b)],maximum_error=err,maximum_tolerance_ratio=ratio)

    def jac_current(self,x,prev,gates,w,t):
        dr=np.imag(self.residual(x[None]+1j*H*self.seeds,prev[None],gates[None],w[None],t))/H
        J=np.zeros((self.d,self.d))
        for rows,cols,colors in self.blocks:
            J[np.ix_(rows,cols)]=dr[colors][:,rows].T
        return J

    def tangent(self,tape,w,ix,validate=True,curvature=False):
        t,alpha,c,phi,ss=[tape[k] for k in ("t","alpha","c","phi","ss")]
        X=self.pack(alpha,c,phi)
        assert X.shape==(len(t),self.d)
        self.validate_binary_conventions(X,ss,t,w)
        S=np.zeros((self.d,12))
        Q=np.zeros((12,6,self.n))
        K=np.zeros((len(t),self.n,12))
        V=np.zeros_like(K)
        wp=w[None]+1j*H*np.diag(self.span)
        if curvature:
            # Directional second implicit derivatives for all diagonal and
            # pairwise-sum directions. Mixed entries follow by polarization.
            # The complex-step second derivative is checked at two scales;
            # it is a numerical curvature estimate, not an interval proof.
            pairs=[(i,j) for i in range(12) for j in range(i+1,12)]
            eye=np.eye(12)
            dirs=np.vstack([eye,np.array([eye[i]+eye[j] for i,j in pairs])])
            nd=len(dirs)
            hs=(2e-3,1e-3)
            U=np.zeros((2,self.d,nd))
            Z=np.zeros((2,nd,6,self.n))
            K2=np.zeros((2,len(t),self.n,nd))
            V2=np.zeros_like(K2)
            dw=dirs*self.span[None]
            max_second_linear_error=0.
        audit_steps=set([1,len(t)//5,len(t)//2,len(t)-1])
        rng=np.random.default_rng(3021+self.source)
        for k in range(1,len(t)):
            x,prev,old,t0=X[k],X[k-1],ss[k-1],float(t[k])
            if curvature:
                Sprev=S.copy()
                Qprev=Q.copy()
            J=self.jac_current(x,prev,old,w,t0)
            B=np.imag(self.residual(x[None],prev[None]+1j*H*S.T,old[None]+1j*H*Q,wp,t0))/H
            # Equilibrate the implicit solve; report a componentwise backward error.
            rs=1/np.maximum(np.max(abs(J),axis=1),1e-300)
            Jr=rs[:,None]*J
            cs=1/np.maximum(np.max(abs(Jr),axis=0),1e-300)
            lu=splu(csc_matrix(Jr*cs[None]))
            # Iterative refinement uses the same equilibrated factorization,
            # but evaluates the residual in extended precision. Retain the
            # original componentwise backward-error gate, including its floor.
            # No change to the forward equations or stationarity criterion.
            def refined_solve(rhs):
                Y=cs[:,None]*lu.solve(-rs[:,None]*rhs)
                def assess(Y):
                    lin=J@Y+rhs
                    den=abs(J)@abs(Y)+abs(rhs)
                    return float(np.max(abs(lin)/np.maximum(den,1e-20)))
                err=assess(Y)
                if err<=1e-8:return Y,err
                JL=J.astype(np.longdouble)
                RL=rhs.astype(np.longdouble)
                best=Y.copy();best_err=err
                for iteration in range(8):
                    residual=JL@Y.astype(np.longdouble)+RL
                    delta=cs[:,None]*lu.solve(-rs[:,None]*np.asarray(residual,dtype=float))
                    if not np.isfinite(delta).all():break
                    Y=Y+delta
                    e=assess(Y)
                    if e<best_err:
                        best=Y.copy();best_err=e
                    if best_err<=1e-8:break
                return best,best_err
            S,err=refined_solve(B.T)
            self.max_linear_backward_error=max(self.max_linear_backward_error,err)
            assert np.isfinite(S).all() and err<1e-7,("implicit tangent solve",k,err)
            Q=np.imag(self.gating(x[None]+1j*H*S.T,old[None]+1j*H*Q))/H
            if curvature:
                ydir=dirs@S.T
                pdir=dirs@Sprev.T
                qdir=np.einsum('ij,jkn->ikn',dirs,Qprev)
                # Evaluate the base with the same complex arithmetic as the
                # displaced residual, to suppress real/complex rounding bias.
                base=self.residual(x[None].astype(complex),prev[None].astype(complex),old[None].astype(complex),w[None].astype(complex),t0).real
                gbase=self.gating(x[None].astype(complex),old[None].astype(complex)).real
                for l,hh in enumerate(hs):
                    Rcomplex=self.residual(x[None]+1j*hh*ydir,prev[None]+1j*hh*pdir,old[None]+1j*hh*qdir,w[None]+1j*hh*dw,t0)
                    d2R=2*(base-Rcomplex.real)/hh**2
                    prevlin=np.imag(self.residual(x[None],prev[None]+1j*H*U[l].T,old[None]+1j*H*Z[l],w[None],t0))/H
                    rhs=(d2R+prevlin).T
                    U[l],e2=refined_solve(rhs)
                    max_second_linear_error=max(max_second_linear_error,e2)
                    assert np.isfinite(U[l]).all() and e2<1e-7,("second tangent solve",k,e2)
                    g2=2*(gbase-self.gating(x[None]+1j*hh*ydir,old[None]+1j*hh*qdir).real)/hh**2
                    Z[l]=g2+np.imag(self.gating(x[None]+1j*H*U[l].T,old[None]+1j*H*Z[l]))/H
                    K2[l,k]=U[l,self.ci[0,1,2]]
                    V2[l,k]=U[l,self.pi[0,0]]-U[l,self.pi[0,2]]
            K[k]=S[self.ci[0,1,2]]
            V[k]=S[self.pi[0,0]]-S[self.pi[0,2]]
            vd=phi[k,1,0]-phi[k,1,2]
            ca=c[k,1,3,0]
            self.kink_margin=np.minimum(self.kink_margin,[np.min(abs(vd+10)),np.min(abs((self.m.upsilon[3,0]*ca-99.8e-6)/2.5e-4-1)),np.min(abs(2e4*(self.m.upsilon[3,0]*ca-99.8e-6)-10))])
            if k in audit_steps and validate:
                for delta in (0.,1e-4):
                    # Off-manifold residual agreement prevents accidental
                    # equality merely because both residuals are near zero.
                    xx=x+delta*rng.normal(size=self.d)*np.maximum(abs(x),1e-3)
                    pp=prev+delta*rng.normal(size=self.d)*np.maximum(abs(prev),1e-3)
                    oo=old+delta*rng.normal(size=old.shape)*np.maximum(abs(old),1e-3)
                    r1=self.residual(xx[None],pp[None],oo[None],w[None],t0)[0]
                    r2=self.original_residual(xx,pp,oo,w,t0)
                    difference=float(np.max(abs(r1-r2)))
                    self.max_residual_difference=max(self.max_residual_difference,difference)
                    np.testing.assert_allclose(r1,r2,atol=5e-12,rtol=1e-8)
                u=rng.normal(size=self.d)
                exact=np.imag(self.residual(x[None]+1j*H*u[None],prev[None],old[None],w[None],t0))[0]/H
                colorerr=float(np.max(abs(exact-J@u))/max(1.,np.max(abs(exact))))
                self.max_coloring_error=max(self.max_coloring_error,colorerr)
                assert colorerr<1e-11
                np.testing.assert_allclose(self.gating(x[None],old[None])[0],ss[k],atol=1e-11,rtol=1e-9)
        assert np.min(self.kink_margin)>1e-8,("nonsmooth gating threshold proximity",self.kink_margin)
        J=np.concatenate([K[ix].reshape(-1,12)/.001,V[ix].reshape(-1,12)/.01],axis=0)
        audit=dict(binary_convention=self.binary_convention_diagnostic,max_residual_difference=self.max_residual_difference,max_linear_backward_error=self.max_linear_backward_error,max_coloring_error=self.max_coloring_error,kink_margin=self.kink_margin.tolist())
        if curvature:
            J2=np.concatenate([K2[:,ix].reshape(2,-1,nd)/.001,V2[:,ix].reshape(2,-1,nd)/.01],axis=1)
            audit["max_second_linear_backward_error"]=max_second_linear_error
            audit["second_complex_steps"]=list(hs)
            return J,audit,J2
        return J,audit
