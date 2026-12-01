import contextlib, json, os, tempfile, time, traceback, multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from smm_i_discrete_tangent import DiscreteTangent
from ednm import model,solver
from ednm_graph_adapter import closed_path
N=7; dt=.001; d=37e-4
E=closed_path(N); G=E.copy()
for i,j,w in [(0,4,.8),(1,5,.5),(2,6,.6)]:G[i,j]=G[j,i]=w
mu=float(os.environ['MU']); G*=mu
cap=3.107547903908609*mu/.17988168474408803; deadline=time.monotonic()+290*60
out=Path('output');out.mkdir(exist_ok=True)
def path(weights):
    a=np.zeros((N,N))
    for i,w in enumerate(weights):a[i,i+1]=a[i+1,i]=w
    return a
def simulate(g,e,source,rate,keep=False):
    solver.graph_glial=g;solver.graph_ecs=e
    with tempfile.TemporaryDirectory() as tmp,open(os.devnull,'w') as sink:
        with contextlib.redirect_stdout(sink):
            solver.solve_system(model.Model(N,d,0,0),tmp+'/',.8,
                dict(j_stim=0.,stim_start=.08,stim_end=.28,N_stim=1,
                     spike_train=np.zeros((2,N)),kcl_rate_tissue=rate,kcl_site=source))
        with np.load(Path(tmp)/'data.npz') as a:
            tape={k:a[k] for k in ('t','alpha','c','phi','ss')}
            t,alpha,c,phi=[tape[k] for k in ('t','alpha','c','phi')]
    assert all(np.isfinite(x).all() for x in (t,alpha,c,phi))
    fr=np.concatenate([alpha,1-alpha.sum(axis=2,keepdims=True)],axis=2)
    assert np.min(fr)>0 and np.min(c[:,:,:3,:,:])>0
    mass=np.einsum('tldu,tlidu->ti',fr,c)
    nsteps=np.clip(np.rint(t/dt).astype(int)-round(.08/dt)+1,0,round(.28/dt)-round(.08/dt))
    expected=mass[0]+(nsteps*dt*rate)[:,None]*np.array([0.,1.,1.,0.])[None,:]
    err=float(np.max(abs(mass-expected)/np.maximum(abs(expected),1e-12)))
    assert err<1e-7,err
    return t,c[:,0,1,2,:],phi[:,0,0,:]-phi[:,0,2,:],err,tape if keep else None
# Uniform initial state and no synapses imply spatially uniform baseline;
# confirm invariance numerically for shortcut and ordinary path before reusing.
b=simulate(E,E,0,0.); b2=simulate(G,E,0,0.)
assert np.max(abs(b[1]-b2[1]))<1e-7 and np.max(abs(b[2]-b2[2]))<1e-6
assert np.max(np.ptp(b[1],axis=1))<1e-7 and np.max(np.ptp(b[2],axis=1))<1e-6
t=b[0]
def response(g,e,src):
    r=simulate(g,e,src,30.)
    assert np.allclose(r[0],t,atol=1e-12,rtol=0)
    return r[1]-b[1],r[2]-b[2],r[3]

case=os.environ['CASE'];kind=os.environ['KIND']
starts=json.loads('{"native_all":{"weights":[3.7113805261762036,3.399989006389207,5.758363096923878,6.391179714166194,2.865959598907228,2.9899175501787605,0.9651563899013875,0.9647424866667372,0.9394193673069651,0.9385948448661228,0.971007290171628,0.9692199636322529],"D2":826861.4957442022,"normalization":826863.4870121911,"source_job":140637887231,"heldout_D2":0},"native_four":{"weights":[8.474858137444306,2.4925621162557867,5.598597482596842,5.926825651861948,2.0838352382607312,6.368167655631993,0.9382466593912773,0.9548444265946907,0.9590688561240434,0.9600444174905934,0.9633131599743694,0.9401345409972259],"D2":317671.65033685043,"normalization":317671.6657690118,"source_job":140637887555,"heldout_D2":886082.0989318339},"reduced_four":{"weights":[1.994179196714625,0.37513842109281853,0.9247889066411873,0.9613584663609465,0.3224618707181531,1.4113869268726624,0.8321862567500204,0.9084478695427105,0.8915798677047202,0.8945149511429321,0.9295919176318238,0.8416227519362158],"D2":2214752.049154898,"normalization":2214752.532778831,"source_job":140637887597,"heldout_D2":4777096.170900217},"reduced_all":{"weights":[0.7404482238792142,0.5106643057546851,0.9055366557915129,0.9954716427135507,0.4366433067749108,0.5888693945715344,0.9049379788194953,0.9264576704686586,0.8558033302958246,0.8526011318429862,0.9433065882233359,0.9172882351555485],"D2":5069442.725427681,"normalization":5069444.529133336,"source_job":140637887652,"heldout_D2":0}}')
prior=starts[case]
train=list(range(N)) if kind=='all' else [0,2,4,6]
test=[i for i in range(N) if i not in train]
ix=np.array([np.argmin(abs(t-x)) for x in np.linspace(.1,.8,15)])
def features(r):
    return np.r_[r[0][ix].ravel()/.001,r[1][ix].ravel()/.01]
def score(r,z):
    k=r[0]-z[0];v=r[1]-z[1];delta=features(r)-features(z)
    return dict(D2=float(delta@delta),K_RMS_mM=float(np.sqrt(np.mean(k*k))),Vm_RMS_mV=float(np.sqrt(np.mean(v*v))),max_K_mM=float(np.max(abs(k))),max_Vm_mV=float(np.max(abs(v))),mass_error=r[2])
target={i:response(G,E,i) for i in range(N)}
lo=np.r_[np.zeros(6),np.full(6,.7)]
hi=np.r_[np.full(6,cap),np.full(6,1.3)]
span=hi-lo
x0=(np.array(prior['weights'])-lo)/span
norm=float(np.sqrt(prior['normalization']))
assert np.all((x0>0)&(x0<1))
threshold=1e-7
goal=1e-8
pairs=[(i,j) for i in range(12) for j in range(i+1,12)]
eye=np.eye(12)
dirs=np.vstack([eye,np.array([eye[i]+eye[j] for i,j in pairs])])
workers=min(4,len(os.sched_getaffinity(0)))
def source_task(args):
    src,x,mode=args
    w=lo+span*x
    sim=simulate(path(w[:6]),path(w[6:]),src,30.,keep=mode!='forward')
    assert np.allclose(sim[0],t,atol=1e-12,rtol=0)
    rr=(sim[1]-b[1],sim[2]-b[2],sim[3])
    r=(features(rr)-features(target[src]))/norm
    if mode=='forward':return dict(src=src,r=r)
    tangent=DiscreteTangent(model.Model(N,d,0,0),dt,span,src)
    result=tangent.tangent(sim[4],w,ix,validate=True,curvature=mode=='curvature')
    J,audit=result[:2]
    print('TANGENT_SOURCE',json.dumps(dict(source=src,mode=mode,**audit)),flush=True)
    return dict(src=src,r=r,J=J/norm,audit=audit,J2=result[2]/norm if len(result)>2 else None)
def save(p,data):
    path0=out/p
    q=path0.with_suffix('.tmp')
    q.write_text(json.dumps(data,indent=2,allow_nan=False))
    q.replace(path0)
def budget():
    if time.monotonic()>deadline:raise TimeoutError('Soft continuation deadline; partial output retained')
def grad_inf(g):
    return float(np.linalg.norm(g,np.inf))
def curvature_matrices(r,J,J2):
    v=np.einsum('i,hid->hd',r,J2)+np.sum((J@dirs.T)**2,axis=0)[None,:]
    mats=[]
    for z0 in v:
        H0=np.diag(z0[:12])
        for k,(i,j) in enumerate(pairs,12):
            H0[i,j]=H0[j,i]=(z0[k]-z0[i]-z0[j])/2
        mats.append(H0)
    H=(4*mats[1]-mats[0])/3
    diff=float(np.linalg.norm(mats[1]-mats[0],2))
    return H,mats,diff
pool=ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork'))
history=[]
cache={}
def calc(x,mode):
    budget()
    x=np.asarray(x)
    key=(tuple(x),mode)
    if key in cache:return cache[key]
    q=list(pool.map(source_task,[(i,x,mode) for i in train],chunksize=1))
    r=np.concatenate([z['r'] for z in q])
    result=dict(x=x,r=r,D2=float((r@r)*norm**2))
    if mode!='forward':
        J=np.concatenate([z['J'] for z in q],axis=0)
        g=J.T@r
        result.update(J=J,g=g,audits=[z['audit'] for z in q])
        if mode=='curvature':
            J2=np.concatenate([z['J2'] for z in q],axis=1)
            H,mats,diff=curvature_matrices(r,J,J2)
            result.update(H=H,mats=mats,curvature_disagreement=diff,eigenvalues=np.linalg.eigvalsh(H))
        record=dict(mode=mode,x=x.tolist(),weights=(lo+span*x).tolist(),D2=result['D2'],gradient=g.tolist(),gradient_inf=grad_inf(g),audits=result['audits'])
        if mode=='curvature':record.update(hessian=H.tolist(),eigenvalues=result['eigenvalues'].tolist(),curvature_disagreement=diff)
        history.append(record)
        save('trace.json',history)
        print('TANGENT_ITERATE',json.dumps(record),flush=True)
    if len(cache)>6:cache.clear()
    cache[key]=result
    return result
def choose_checkpoint(z,reason):
    record=dict(case=case,prior=prior,reason=reason,x=z['x'].tolist(),weights=(lo+span*z['x']).tolist(),D2=z['D2'],gradient=z['g'].tolist(),gradient_inf=grad_inf(z['g']))
    save('checkpoint.json',record)
    print('TANGENT_CHECKPOINT',json.dumps(record),flush=True)
def project_grad(x,g):
    return grad_inf(x-np.clip(x-g,0,1))
# First obtain an independently audited exact-discrete tangent. The old
# objectives are used only for normalization and initialization.
z=calc(x0,'tangent')
assert abs(z['D2']-prior['D2'])<=max(.05,1e-7*prior['D2']),('old objective reproducibility',z['D2'],prior['D2'])
choose_checkpoint(z,'validated first tangent')
selected=z
failure=None
try:
    # A first curvature estimate is useful both to detect a saddle and
    # to polish the already nearly stationary interior point.
    z=calc(selected['x'],'curvature')
    selected=z
    H=z['H'].copy()
    choose_checkpoint(selected,'curvature at saved candidate')
    for k in range(8):
        budget()
        g=selected['g']
        if grad_inf(g)<=goal:break
        ev,U=np.linalg.eigh(H)
        floor=max(1e-10,float(np.max(abs(ev)))*1e-7)
        p=-U@((U.T@g)/np.maximum(ev,floor))
        # Bound step to the local smooth branch and to the original box.
        p*=min(1.,.03/max(grad_inf(p),1e-300))
        for j in range(12):
            if p[j]>0:p*=min(1.,.9*(1-selected['x'][j])/p[j])
            elif p[j]<0:p*=min(1.,-.9*selected['x'][j]/p[j])
        accepted=False
        for shrink in (1.,.5,.25):
            trial=calc(selected['x']+shrink*p,'tangent')
            if (grad_inf(trial['g'])<grad_inf(g) and trial['D2']<=selected['D2']+max(.002,1e-9*prior['D2'])) or (trial['D2']<selected['D2']-max(.002,1e-9*prior['D2'])):
                # BFGS is applied to the *full* objective Hessian estimate,
                # not merely the Gauss-Newton matrix.
                dx=trial['x']-selected['x'];dg=trial['g']-g
                Hp=H@dx
                a=float(dx@dg);b0=float(dx@Hp)
                if a>0 and b0>0:H=H+np.outer(dg,dg)/a-np.outer(Hp,Hp)/b0
                selected=trial
                choose_checkpoint(selected,'accepted gradient polish')
                accepted=True;break
        if not accepted:break
    selected=calc(selected['x'],'curvature')
    choose_checkpoint(selected,'final two-resolution curvature')
except TimeoutError as e:
    failure=str(e)
    print('TANGENT_SOFT_STOP',failure,flush=True)
# Independent whole-trajectory finite-difference audit. These are not
# derivatives of the reconstructed residual and use the pinned forward code.
# Two fourth-order Richardson estimates use the nested steps below.
x=selected['x'];w=lo+span*x; r=selected['r'];J=selected['J'];g=selected['g']
audits=[]
Hs=(.002,.001,.0005)
rng=np.random.default_rng(72631)
audit_dirs=np.vstack([eye,rng.normal(size=(3,12))])
audit_dirs[12:]/=np.linalg.norm(audit_dirs[12:],axis=1,keepdims=True)
try:
    for i,v in enumerate(audit_dirs):
        budget()
        points=[x+sign*h*v for h in Hs for sign in (1.,-1.)]
        assert all(np.all((p>0)&(p<1)) for p in points)
        args=[(src,p,'forward') for p in points for src in train]
        zz=list(pool.map(source_task,args,chunksize=1))
        curves=[np.concatenate([a['r'] for a in zz[k*len(train):(k+1)*len(train)]]) for k in range(len(points))]
        d1=[(curves[2*j]-curves[2*j+1])/(2*h) for j,h in enumerate(Hs)]
        d2=[(curves[2*j]-2*r+curves[2*j+1])/h**2 for j,h in enumerate(Hs)]
        d1r=[(4*d1[j+1]-d1[j])/3 for j in (0,1)]
        d2r=[(4*d2[j+1]-d2[j])/3 for j in (0,1)]
        g_fd=[float(r@a) for a in d1r]
        h_fd=[float(a@a+r@b0) for a,b0 in zip(d1r,d2r)]
        tangent_direction=J@v
        rec=dict(direction=v.tolist(),steps=list(Hs),gradient_tangent=float(g@v),gradient_fd=g_fd,gradient_disagreement=float(max(abs(a-g@v) for a in g_fd)),relative_J_error=float(max(np.linalg.norm(a-tangent_direction) for a in d1r)/max(np.linalg.norm(tangent_direction),1e-15)),curvature_fd=h_fd)
        if 'H' in selected:rec['curvature_tangent']=float(v@selected['H']@v)
        audits.append(rec)
        save('trajectory_audits.json',audits)
        print('TANGENT_TRAJECTORY_AUDIT',json.dumps(rec),flush=True)
except TimeoutError as e:
    failure=str(e)
    print('TANGENT_SOFT_STOP',failure,flush=True)
pool.shutdown()
fit={i:response(path(w[:6]),path(w[6:]),i) for i in range(N)}
scores={str(i):score(fit[i],target[i]) for i in range(N)}
D2=sum(scores[str(i)]['D2'] for i in train)
held=sum(scores[str(i)]['D2'] for i in test)
assert abs(D2-selected['D2'])<max(.01,1e-8*D2)
# All fitted points must be interior for this unconstrained Hessian test.
interior=float(min(np.min(x),np.min(1-x)))>1e-7
complete=len(audits)==len(audit_dirs)
if len(audits)>=12:
    gf=np.array([a['gradient_fd'] for a in audits[:12]])
    independent_gradient_inf=float(np.max(abs(gf)))
    independent_disagreement=float(np.max(abs(gf[:,0]-gf[:,1])))
    gradient_match=float(np.max(abs(gf-g[:,None])))
else:
    independent_gradient_inf=independent_disagreement=gradient_match=None
first_pass=bool(complete and interior and grad_inf(g)<=threshold and independent_gradient_inf<=threshold and independent_disagreement<=threshold and gradient_match<=threshold and all(a['relative_J_error']<=1e-5 for a in audits))
curvature_pass=False
curv=None
if 'H' in selected:
    lam=float(np.min(selected['eigenvalues']))
    diff=selected['curvature_disagreement']
    err=max((max(abs(a['curvature_tangent']-v) for v in a['curvature_fd']) for a in audits),default=None)
    curvature_pass=bool(complete and interior and lam>max(10*diff,1e-7) and err is not None and err<max(.1*lam,1e-6))
    curv=dict(hessian=selected['H'].tolist(),eigenvalues=selected['eigenvalues'].tolist(),two_resolution_spectral_disagreement=diff,max_directional_curvature_disagreement=err,numerical_positive_curvature_gate=curvature_pass)
summary=dict(case=case,mu=mu,dt_s=dt,prior=prior,weights=w.tolist(),source_train=train,source_test=test,bounds=[lo.tolist(),hi.tolist()],normalization_D2_prior=norm**2,train_D2=D2,heldout_D2=held,scores=scores,gradient=g.tolist(),gradient_inf=grad_inf(g),projected_gradient_inf=project_grad(x,g),threshold=threshold,interior=interior,independent_gradient_inf=independent_gradient_inf,independent_gradient_disagreement=independent_disagreement,gradient_match=gradient_match,trajectory_audits_complete=complete,numerical_stationarity_gate=first_pass,curvature=curv,first_and_second_order_gate=bool(first_pass and curvature_pass),partial_failure=failure,noise_K_mM=.001,noise_Vm_mV=.01,samples_s=t[ix].tolist(),tangent_audits=selected['audits'])
save('summary.json',summary)
arrays={'t':t}
for i in range(N):
    for label,v in [('target',target[i]),('fit',fit[i])]:
        arrays[f'{label}_K_{i}']=v[0];arrays[f'{label}_V_{i}']=v[1]
np.savez_compressed(out/'responses.npz',**arrays)
print('TANGENT_RESULT',json.dumps(summary),flush=True)
