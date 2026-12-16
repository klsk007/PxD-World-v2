"""Full-grid projection audit. No predicted coefficients or blind grids are used."""
import json, time, math
from pathlib import Path

import numpy as np
from scipy.special import beta, hyp1f1, roots_legendre
import torch
from e3nn import o3

OLD = Path('../pxd_world_v2_dft1616')
INDICES = [56, 332, 4, 1476, 1536, 1562, 1579, 1560, 1557, 1565,
           0, 457, 555, 1390, 1457, 1567, 1614, 503, 1399, 392]
WIDTHS = [.135, .23, .38, .58, .9, 1.6, .30, .73, .18, 1.19, .48, 2.25]
KS = [3, 6, 8, 10, 12]
L = np.repeat(np.arange(7), 2*np.arange(7)+1)
R = 4.5
nodes, weights = roots_legendre(180)
r = (nodes+1)*R/2
dv = r**2*weights*R/2

def tables(length):
    s = np.array(WIDTHS)*np.clip((length/.65)**.3, .82, 1.18)
    raw = np.exp(-.5*(r[:,None]/s)**2)*(1-(r[:,None]/R)**2)**3
    mixes, errors = [], []
    for l in range(7):
        design = raw * (r**l * np.sqrt(dv))[:,None]
        q, t = np.linalg.qr(design)
        mix = np.linalg.inv(t)*np.sign(t.diagonal())
        check = design@mix
        errors.append(np.max(abs(check.T@check-np.eye(len(s)))))
        mixes.append(mix)
    a = 1.5
    I = math.sqrt(4*math.pi)*.5*R**3*beta(a,4)*hyp1f1(a,a+4,-.5*(R/s)**2)
    return s, np.array(mixes)[L], I@mixes[0], max(errors)

def gpu(x):
    return torch.as_tensor(x,device='cuda')

def audit(folder, row, old):
    g = np.load(folder/'geometry.npz')
    cell = g['cell'].astype(float)
    z = g['numbers'].astype(int)
    y = np.load(folder/'total.npy').astype(float)
    shape = np.array(y.shape)
    scale = 100/y.mean()
    y = gpu((y-np.load(folder/'sad.npy')).ravel())
    n = len(z)
    step = cell/shape[:,None]
    extent = np.ceil(R*np.linalg.norm(np.linalg.inv(step),axis=0)+.5).astype(int)
    offsets = torch.cartesian_prod(*(torch.arange(-i,i+1,device='cuda') for i in extent))
    d = offsets.double()@gpu(step)
    keep = d.norm(dim=-1)<R+np.linalg.norm(step,axis=1).sum()*.5
    d, offsets = d[keep], offsets[keep]
    centers = g['positions']@np.linalg.inv(step)
    phi = y.new_empty(len(y),n,49,15)
    ws, errs = [], []
    for i,zi in enumerate(z):
        origin = np.rint(centers[i]).astype(int)
        v = d + gpu((origin-centers[i])@step)
        ix = (((offsets+gpu(origin))%gpu(shape))*gpu(np.array([shape[1]*shape[2],shape[2],1]))).sum(-1)
        sh = o3.spherical_harmonics(list(range(7)),v[:,[1,2,0]],normalize=False,normalization='integral')
        s0 = old['sigma'][zi].numpy()
        s, mix, w, err = tables(s0[0]/.65)
        errs.append(err)
        ws.append(np.r_[old['I'][zi].numpy(),w])
        r2 = v.square().sum(1,keepdim=True)
        env = torch.exp(-.5*r2/gpu(np.r_[s0,s]).square())
        env[:,:3] *= (1-r2/16).clamp_min(0)**6
        env[:,3:] *= (1-r2/R**2).clamp_min(0)**3
        block = y.new_zeros(len(y),49,15)
        for j in range(0,len(d),131072):
            sl = slice(j,j+131072)
            block.index_add_(0,ix[sl],sh[sl,:,None]*env[sl,None,:])
        block[:,:,:3] *= gpu(old['amplitude'][zi].numpy()[:,L].T)
        phi[:,i,:,:3] = block[:,:,:3]
        phi[:,i,:,3:] = torch.bmm(block[:,:,3:].transpose(0,1),gpu(mix)).transpose(0,1)
        del block, sh, env
    phi = phi.flatten(1)
    norms = phi.norm(dim=0).clamp_min(1e-15)
    phi /= norms
    gram = phi.T@phi
    rhs = phi.T@y
    normal = y.new_zeros(n,49,15)
    normal[:,0,:] = gpu(np.array(ws))
    normal = normal.flatten()/norms
    scores = {}
    for k in KS:
        ind = torch.arange(phi.size(1),device='cuda').view(-1,15)[:, :3 if k==3 else 3+k]
        if k!=3:
            ind = ind[:,3:]
        ind = ind.flatten()
        A = gram[ind[:,None],ind]
        A.diagonal().add_(1.e-11)
        b, w = rhs[ind],normal[ind]
        c, u = torch.cholesky_solve(torch.stack((b,w),1),torch.linalg.cholesky(A)).T
        constrained = c-u*((c@w)/(u@w))
        fit = y.new_zeros(phi.size(1),2)
        fit[ind] = torch.stack((c,constrained),1)
        res = phi@fit-y[:,None]
        free, neutral = (scale*res.abs().mean(0)).tolist()
        scores[k] = dict(free_pct=free, neutral_pct=neutral, charge_e=float(constrained@w),
                         relative_l2=float(res[:,1].norm()/y.norm()))
    return dict(id=row['id'],species=row['species'],atoms=n,voxels=len(y),scores=scores,
                max_abs_radial_gram_error=max(errs))

def main():
    t = time.perf_counter()
    m = json.loads((OLD/'probes_manifest.json').read_text())
    old = torch.load(next(OLD.glob('*.pt')),map_location='cpu',weights_only=False)['decoder']
    rows = []
    for i in INDICES:
        row = m['records'][i]
        f = next(Path(x)/row['id'] for x in m['roots'] if (Path(x)/row['id']).is_dir())
        result = audit(f,row,old)
        rows.append(result)
        print(row['id'],row['species'],[round(v['neutral_pct'],5) for v in result['scores'].values()],time.perf_counter()-t)
    means = {k:{metric:float(np.mean([x['scores'][k][metric] for x in rows]))
                for metric in ('free_pct','neutral_pct','relative_l2')} for k in KS}
    report = dict(seconds=time.perf_counter()-t,gpu=torch.cuda.get_device_name(),widths_A=WIDTHS,
                  method='Periodic full-grid FP64 L2 ridge 1e-11 on unit columns; per-cell L1 E_rho in percent. K3 v2 checkpoint. K>3 nested PAW-scaled Gaussian QR, cutoff 4.5 A, cubic taper in squared radius.',
                  means=means, cases=rows)
    Path('audit_cholesky.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(means)
if __name__=='__main__':
    main()