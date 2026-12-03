# %% CELL 0 -- SETUP AND USER SETTINGS
"""DNF -> ReLU MLP -> untied POS/NEG Top-K SAE -> bias-aware Fi + executions.
Colab-ready, self-contained. Extends the 8->8->8->2, 1.5-valued DNF, POS/NEG
and D_enc / D_dec conventions of the earlier JaMA/Fi experiment.
"""
import os, json, csv, math, random, shutil, zipfile, time, copy
from pathlib import Path
from dataclasses import dataclass
import numpy as np
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as TF
except ModuleNotFoundError as exc:
    if exc.name != 'torch':
        raise
    torch = nn = TF = None  # archived experiments use NumPy
import matplotlib.pyplot as plt

# CONFIGURATION: change only this section for new experiments.
SEED = 43
N_DNFS = 1                          # initial experiment
N_VARS = 8                          # x0,...,x7, 0-based
INPUT_SCALE = 1.5                   # original DNF experiment convention
# Supply one DNF as a list of clauses.  Each literal is 'x3' or '~x3'.
# To use generated random DNFs, set USER_DNFS=[] (N_DNFS controls count).
USER_DNFS = [
    [["x7", "x2"], ["x5", "x6"], ["x1", "x4"]],
]
RANDOM_NUM_CLAUSES = 3
RANDOM_CLAUSE_SIZE = 2
RANDOM_ALLOW_NEGATION = False
# Original network: 8 -> 8 -> 8 -> 2 with two ReLU layers.
H1 = 8
H2 = 8
N_CLASSES = 2
TRAIN_N = 16000
BATCH_SIZE = 256
NET_EPOCHS = 125
NET_LR = 2e-3
TRUTH_ACC_MIN = 0.99               # no representations for badly trained networks
SAE_ANALYSIS_N = 4096
K_STREAM = 32                       # original default, per POS/NEG stream
SAE_TOPK = 8
SAE_STEPS = 600                     # raise to 1200 to match prior SAE experiments
SAE_BATCH = 256
SAE_LR = 2e-3
SAE_COH = 0.01
SAE_SPARSITY = 0.0003
N_EXECUTIONS = 40                  # deliberately NOT the whole truth table
N_TOGGLE_EXPERIMENTS = 24
N_FEATURE_INTERVENTIONS = 32
N_VERBOSE_TRACES = 10
TOP_EDGES_PER_ROW = 6
EDGE_AUDIT_ROTATIONS = 32           # set to 0 to skip the private audit on new runs
EDGE_AUDIT_SEED = 1743
# To replay old weights, supply (per-DNF blind ZIP, matching private ZIP).
# Earlier exports use SAE_TOPK above. New ones record Top-K in the blind metadata.
EDGE_AUDIT_SAVED_PACKS = None
# Set to 192 to run the matched-SAE comparison. The original run mode is the default.
MATCHED_SAE_TRIALS = 0
MATCHED_REPLICA_PACK = None  # optional DNF_PRIVATE_KEYS_AND_TESTS_DO_NOT_SEND.zip
MATCHED_REPLICA_TRIALS = 128
# Optional simplicity study; supported suites are listed in the study section below.
SIMPLICITY_SUITE = None
SIMPLICITY_MATCHED_RESULTS = None  # DNF_matched_SAE_results.zip for suites that use archived DNF
SIMPLICITY_OUTPUT = 'C_simplicity_study.zip'
SIMPLICITY_WORKERS = 1
# Choose logic, mixed-boolean, continuous, trained-networks or all to train new dictionaries.
DISCOVERY_SUITE = None
DISCOVERY_PRIOR_RESULTS = None  # C_simplicity_results.zip, for the saved MLP weights
DISCOVERY_OUTPUT = 'Dictionary_discovery_results.zip'
# Select native-matrix, native-transfer, general, or all to train for readout cost.
RATE_SAE_SUITE = None
RATE_SAE_OUTPUT = 'Rate_SAE_results.zip'
EXTEND_RATE_SAE = False  # New DNF, CNF, factor density sweep and measured data
EXTENDED_RATE_OUTPUT = 'SAE_extension_results.zip'
HARD_GENERAL_SAE = False
HARD_GENERAL_OUTPUT = 'Hard_general_SAE_results.zip'
GENERAL_SAE = False
GENERAL_SAE_OUTPUT = 'General_SAE_results.zip'
SINGLE_NETWORK_SAE = False
SINGLE_NETWORK_OUTPUT = 'Single_network_SAE_results.zip'
EXPORT_ABLATIONS = True
DOWNLOAD_IN_COLAB = True          # automatically download blind + private bundles
OUT_ROOT = Path('/content/dnf_fi_astra_runs' if os.path.exists('/content') else './dnf_fi_astra_runs')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if torch is not None else None
if DEVICE is not None and DEVICE.type == 'cpu':
    torch.set_num_threads(min(4, os.cpu_count() or 2))
print('Device:', DEVICE or 'CPU (NumPy replay)', '| Output:', OUT_ROOT.resolve())

# %% CELL 1 -- DNF DATA + ORIGINAL ReLU NETWORK

def set_seed(s):
    np.random.seed(s)
    random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def normalize_dnf(clauses):
    if not isinstance(clauses, (list, tuple)) or not clauses: raise ValueError('DNF must have clauses')
    out=[]
    for clause in clauses:
        if not clause: raise ValueError('Empty clause')
        c=[]
        for lit in clause:
            if isinstance(lit, str):
                neg = lit.startswith('~')
                t = lit[1:] if neg else lit
                if not (t.startswith('x') and t[1:].isdigit()): raise ValueError(f'Invalid literal: {lit}')
                j = int(t[1:])
            elif isinstance(lit, int):
                if lit < 0: raise ValueError('Use ~x3 for a negated literal, not a negative integer')
                j, neg = lit, False
            else: raise ValueError(f'Invalid literal: {lit}')
            if not 0 <= j < N_VARS: raise ValueError(f'Index {j} out of range')
            name = ('~' if neg else '')+'x'+str(j)
            if name not in c: c.append(name)
        for name in c:
            opposite = ('x'+name[2:]) if name.startswith('~') else ('~'+name)
            if opposite in c:
                raise ValueError(f'Contradictory clause: {c}')
        out.append(c)
    return out

def random_dnf(seed):
    rng=np.random.default_rng(seed)
    needed=RANDOM_NUM_CLAUSES*RANDOM_CLAUSE_SIZE
    if needed > N_VARS: raise ValueError('Need clauses*size <= N_VARS for disjoint random DNFs')
    order=rng.permutation(N_VARS)
    result=[]
    for c in range(RANDOM_NUM_CLAUSES):
        group=order[c*RANDOM_CLAUSE_SIZE:(c+1)*RANDOM_CLAUSE_SIZE]
        result.append([('~' if RANDOM_ALLOW_NEGATION and rng.random()<.35 else '')+f'x{int(j)}' for j in group])
    return normalize_dnf(result)

def bits_all(n):
    return np.array([[(v>>j)&1 for j in range(n)] for v in range(1<<n)], dtype=np.float32)

def dnf_y(bits, clauses):
    mask=np.zeros((len(bits),), dtype=bool)
    for clause in clauses:
        term=np.ones(len(bits), dtype=bool)
        for lit in clause:
            neg=lit.startswith('~')
            j=int(lit[2:] if neg else lit[1:])
            term &= (bits[:,j]<0.5) if neg else (bits[:,j]>0.5)
        mask |= term
    return mask.astype(np.int64)

def make_balanced_train_set(bits, labels, n, seed):
    rng=np.random.default_rng(seed)
    pos=np.flatnonzero(labels==1); neg=np.flatnonzero(labels==0)
    if len(pos)==0 or len(neg)==0: raise ValueError('DNF is constant over binary inputs')
    ids=np.r_[rng.choice(pos,n//2,replace=True),rng.choice(neg,n-n//2,replace=True)]
    rng.shuffle(ids)
    return (bits[ids]*INPUT_SCALE).astype(np.float32), labels[ids]

if nn is not None:
    class OriginalMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1=nn.Linear(N_VARS,H1)
            self.fc2=nn.Linear(H1,H2)
            self.fc3=nn.Linear(H2,2)
        def forward(self,x):
            return self.fc3(TF.relu(self.fc2(TF.relu(self.fc1(x)))))
        def all_layers(self,x):
            u1=self.fc1(x); h1=TF.relu(u1)
            u2=self.fc2(h1); h2=TF.relu(u2)
            logits=self.fc3(h2)
            return dict(u1=u1,h1=h1,u2=u2,h2=h2,logits=logits)

def torch_eval(model, xnp, batch=4096):
    with torch.no_grad():
        model.eval()
        result=[]
        for beg in range(0,len(xnp),batch):
            x=torch.as_tensor(xnp[beg:beg+batch], device=DEVICE, dtype=torch.float32)
            ans=model.all_layers(x)
            result.append({k:v.cpu().numpy() for k,v in ans.items()})
        return {k:np.concatenate([e[k] for e in result],axis=0) for k in result[0]}

def train_network(clauses, seed):
    if torch is None:
        raise ImportError('Install PyTorch to train a new MLP, or supply saved packs to replay an existing network.')
    set_seed(seed)
    bits=bits_all(N_VARS); labels=dnf_y(bits,clauses)
    Xtr,Ytr=make_balanced_train_set(bits,labels,TRAIN_N,seed+3)
    truth_input=bits*INPUT_SCALE
    net=OriginalMLP().to(DEVICE)
    opt=torch.optim.Adam(net.parameters(),lr=NET_LR)
    Xtr_t=torch.as_tensor(Xtr,device=DEVICE); Ytr_t=torch.as_tensor(Ytr,device=DEVICE)
    n=len(Xtr)
    best_acc=0.
    for epoch in range(1,NET_EPOCHS+1):
        net.train()
        order=torch.randperm(n,device=DEVICE)
        for start in range(0,n,BATCH_SIZE):
            q=order[start:start+BATCH_SIZE]
            logits=net(Xtr_t[q]); loss=TF.cross_entropy(logits,Ytr_t[q])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if epoch==1 or epoch%10==0 or epoch==NET_EPOCHS:
            out=torch_eval(net,truth_input)
            acc=float((out['logits'].argmax(axis=1)==labels).mean())
            best_acc=max(best_acc,acc)
            print(f'  network epoch {epoch:3d}  truth-table accuracy {acc:.4f}')
            if acc >= 1.0-1e-10: break
    out=torch_eval(net,truth_input)
    acc=float((out['logits'].argmax(axis=1)==labels).mean())
    if acc < TRUTH_ACC_MIN:
        raise RuntimeError(f'Network only learned {acc:.2%} of DNF truth table; retry/increase NET_EPOCHS or widths.')
    return net, bits, labels, dict(truth_accuracy=acc,epochs=epoch,train_n=TRAIN_N)

# %% CELL 2 -- UNTIED SAE FEATURE DICTIONARIES (POS AND NEG)
if nn is not None:
    class UntiedTopKSAE(nn.Module):
        """Learns D=encoder rows and D^-1=decoder columns (NOT a literal inverse).
        encoder weights: (K, d), decoder weight: (d, K), distinct biases.
        Exact coding: z=TopK(ReLU(D x + b_enc)); reconstruction xhat=Dinv z+b_dec.
        """
        def __init__(self,dim,K,topk):
            super().__init__()
            self.enc=nn.Linear(dim,K,bias=True)
            self.dec=nn.Linear(K,dim,bias=True)
            self.topk=min(K,topk)
            nn.init.normal_(self.enc.weight, std=.12)
            nn.init.normal_(self.dec.weight, std=.12)
            nn.init.zeros_(self.enc.bias)
            nn.init.zeros_(self.dec.bias)
        def encode(self,x):
            a=self.enc(x)
            r=TF.relu(a)
            inds=torch.topk(r,k=self.topk,dim=1).indices
            keep=torch.zeros_like(r,dtype=torch.bool).scatter_(1,inds,True) & (a>0)
            return r*keep.to(r.dtype),a,keep
        def forward(self,x):
            z,a,keep=self.encode(x)
            return self.dec(z),z,a,keep

def train_sae(data,seed,steps=SAE_STEPS):
    set_seed(seed)
    vals=torch.tensor(np.asarray(data,np.float32),device=DEVICE)
    dim=vals.shape[1]; K=K_STREAM
    auto=UntiedTopKSAE(dim,K,SAE_TOPK).to(DEVICE)
    opt=torch.optim.Adam(auto.parameters(),lr=SAE_LR)
    rng=np.random.default_rng(seed)
    for step in range(steps):
        idx=rng.integers(0,len(vals),size=min(SAE_BATCH,len(vals)))
        batch=vals[idx]
        recon,z,_,_=auto(batch)
        rec=TF.mse_loss(recon,batch)
        # Penalize similar decoder columns; weakly encourage sparse nonzero codes.
        D=TF.normalize(auto.dec.weight.T,dim=1)
        gram=D@D.T
        coh=((gram-torch.eye(K,device=DEVICE))**2).mean()
        loss=rec+SAE_COH*coh+SAE_SPARSITY*z.mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    auto.eval()
    with torch.no_grad():
        recon,z,_,_=auto(vals)
        mse=float(TF.mse_loss(recon,vals).item())
        var=float(vals.var().item())
        spars=float((z>0).float().sum(1).mean().item())
    return auto,dict(mse=mse,nmse=mse/(var+1e-9),mean_active=spars)

def sae_encode_np(sae, arr):
    with torch.no_grad():
        v=torch.as_tensor(arr,dtype=torch.float32,device=DEVICE)
        z,a,g=sae.encode(v)
        recon=sae.dec(z)
        return dict(z=z.cpu().numpy(),a=a.cpu().numpy(),gate=g.cpu().numpy().astype(np.int8),
                    recon=recon.cpu().numpy())

def sae_params(sae):
    return dict(D=sae.enc.weight.detach().cpu().numpy().astype(np.float64),
                e=sae.enc.bias.detach().cpu().numpy().astype(np.float64),
                P=sae.dec.weight.detach().cpu().numpy().astype(np.float64),
                d=sae.dec.bias.detach().cpu().numpy().astype(np.float64))

def fit_four_saes(net,inputs,seed):
    run=torch_eval(net,inputs)
    signals={'L1_POS':np.maximum(run['u1'],0), 'L1_NEG':np.maximum(-run['u1'],0),
             'L2_POS':np.maximum(run['u2'],0), 'L2_NEG':np.maximum(-run['u2'],0)}
    saes={};stats={}
    for i,(name,data) in enumerate(signals.items()):
        print('  training untied SAE:',name)
        saes[name],stats[name]=train_sae(data,seed+77+i)
        print('    reconstruction normalized MSE:',round(stats[name]['nmse'],4),
              '| mean active:',round(stats[name]['mean_active'],2))
    return saes,stats

# %% CELL 3 -- BIAS-AWARE F, SAMPLE-SPECIFIC GATES, TRACES

def weights(net):
    def a(v):return v.detach().cpu().numpy().astype(np.float64).copy()
    return {f'W{i}':a(getattr(net,f'fc{i}').weight) for i in (1,2,3)} | \
           {f'b{i}':a(getattr(net,f'fc{i}').bias) for i in (1,2,3)}

def build_virtual_maps(net,saes):
    P={name:sae_params(sae) for name,sae in saes.items()}
    w=weights(net)
    W1,W2,W3=(w[f'W{i}'] for i in (1,2,3))
    b1,b2,b3=(w[f'b{i}'] for i in (1,2,3))
    p1,n1,p2,n2=(P[k] for k in ('L1_POS','L1_NEG','L2_POS','L2_NEG'))
    k=K_STREAM
    # From x to signed POS/NEG features BEFORE ReLU gates and TopK.
    F1=np.vstack((p1['D']@W1,-n1['D']@W1))
    bF1=np.r_[p1['D']@b1+p1['e'],-n1['D']@b1+n1['e']]
    # Only positive first-layer preactivation survives ReLU into layer 2.
    F2_from_pos=np.vstack((p2['D']@W2@p1['P'], -n2['D']@W2@p1['P']))
    F2=np.concatenate((F2_from_pos,np.zeros((2*k,k))),axis=1)
    pre2_base=W2@p1['d']+b2
    bF2=np.r_[p2['D']@pre2_base+p2['e'],-n2['D']@pre2_base+n2['e']]
    # Only POS layer-2 stream contributes directly to output: h2=ReLU(u2).
    C3=np.concatenate((W3@p2['P'],np.zeros((2,k))),axis=1)
    bC3=W3@p2['d']+b3
    return dict(F1=F1,F2=F2,C3=C3,bF1=bF1,bF2=bF2,bC3=bC3,
                F_total=C3@F2@F1,b_total=C3@(F2@bF1+bF2)+bC3,
                p=P,w=w)

def make_executions(net,saes,xvalues):
    R=torch_eval(net,xvalues)
    streams={'L1_POS':np.maximum(R['u1'],0), 'L1_NEG':np.maximum(-R['u1'],0),
             'L2_POS':np.maximum(R['u2'],0), 'L2_NEG':np.maximum(-R['u2'],0)}
    code={key:sae_encode_np(saes[key],val) for key,val in streams.items()}
    for key in code:
        R[f'z_{key}']=code[key]['z']
        R[f'gate_{key}']=code[key]['gate']
        R[f'raw_{key}']=code[key]['a']
    R['x']=np.asarray(xvalues,dtype=np.float64)
    R['z1']=np.concatenate((R['z_L1_POS'],R['z_L1_NEG']),axis=1)
    R['z2']=np.concatenate((R['z_L2_POS'],R['z_L2_NEG']),axis=1)
    R['m1']=(R['u1']>0).astype(np.int8)
    R['m2']=(R['u2']>0).astype(np.int8)
    R['gap']=R['logits'][:,1]-R['logits'][:,0]
    R['pred']=R['logits'].argmax(axis=1).astype(np.int64)
    return R

def gated_maps(ex, maps):
    """At each execution return affine maps valid INSIDE the observed gate region.
    L1 map to SAE features is exact; L2 map uses approximate SAE1 decoder.
    """
    p=maps['p']; w=maps['w']; K=p['L1_POS']['P'].shape[1]
    p1,n1,p2,n2=(p[k] for k in ('L1_POS','L1_NEG','L2_POS','L2_NEG'))
    W1,W2=w['W1'],w['W2']; b1,b2=w['b1'],w['b2']
    fs1=[];bs1=[];fs2=[];bs2=[]
    for i in range(len(ex['x'])):
        m1=ex['m1'][i].astype(np.float64); m1neg=1-m1
        m2=ex['m2'][i].astype(np.float64); m2neg=1-m2
        q1p=ex['gate_L1_POS'][i].astype(np.float64); q1n=ex['gate_L1_NEG'][i].astype(np.float64)
        q2p=ex['gate_L2_POS'][i].astype(np.float64); q2n=ex['gate_L2_NEG'][i].astype(np.float64)
        # q and m are fixed to the observed execution.
        A1p=q1p[:,None]*(p1['D']*m1[None,:])@W1
        A1n=q1n[:,None]*(-n1['D']*m1neg[None,:])@W1
        B1p=q1p*(p1['D']@(m1*b1)+p1['e'])
        B1n=q1n*(-n1['D']@(m1neg*b1)+n1['e'])
        A1=np.vstack((A1p,A1n)); B1=np.r_[B1p,B1n]
        base=W2@p1['d']+b2
        A2p=q2p[:,None]*(p2['D']*m2[None,:])@W2@p1['P']
        A2n=q2n[:,None]*(-n2['D']*m2neg[None,:])@W2@p1['P']
        A2=np.concatenate((np.vstack((A2p,A2n)),np.zeros((2*K,K))),axis=1)
        B2p=q2p*(p2['D']@(m2*base)+p2['e'])
        B2n=q2n*(-n2['D']@(m2neg*base)+n2['e'])
        B2=np.r_[B2p,B2n]
        fs1.append(A1);bs1.append(B1);fs2.append(A2);bs2.append(B2)
    return dict(F1_x=np.stack(fs1),b1_x=np.stack(bs1),
                F2_x=np.stack(fs2),b2_x=np.stack(bs2))

def assess_fidelity(net,saes,maps,ex,gated):
    X=ex['x'].astype(np.float64)
    z1_g=np.einsum('nij,nj->ni',gated['F1_x'],X)+gated['b1_x']
    z2_g=np.einsum('nij,nj->ni',gated['F2_x'],ex['z1'])+gated['b2_x']
    lg_codes=ex['z2']@maps['C3'].T+maps['bC3']
    lg_gate=z2_g@maps['C3'].T+maps['bC3']
    lg_linear=(maps['F_total']@X.T).T+maps['b_total']
    p=maps['p']
    h1_hat=ex['z_L1_POS']@p['L1_POS']['P'].T+p['L1_POS']['d']
    h2_hat=ex['z_L2_POS']@p['L2_POS']['P'].T+p['L2_POS']['d']
    denom=lambda y:float(np.mean(y*y)+1e-8)
    metrics=dict(
        max_err_exact_gated_L1=float(np.max(np.abs(z1_g-ex['z1']))),
        nmse_h1=float(np.mean((h1_hat-ex['h1'])**2)/denom(ex['h1'])),
        nmse_h2=float(np.mean((h2_hat-ex['h2'])**2)/denom(ex['h2'])),
        mse_pred_from_actual_L2_SAE=float(np.mean((lg_codes-ex['logits'])**2)),
        mse_pred_from_gated_F=float(np.mean((lg_gate-ex['logits'])**2)),
        mse_pred_from_ungated_F=float(np.mean((lg_linear-ex['logits'])**2)),
        acc_output_from_actual_L2_SAE=float(np.mean(lg_codes.argmax(1)==ex['pred'])),
        acc_output_from_gated_F=float(np.mean(lg_gate.argmax(1)==ex['pred']))
    )
    assert metrics['max_err_exact_gated_L1']<1e-3, 'Internal sign/mask/bias error in the L1 gated affine map'
    return metrics,dict(lg_codes=lg_codes,lg_gate=lg_gate,lg_linear=lg_linear,z2_g=z2_g)

# %% CELL 4 -- BLIND TRACE SELECTION AND INTERVENTIONS

def choose_probe_rows(bits,net,seed,number):
    """Choose by model behavior, not by hidden clause labels."""
    rng=np.random.default_rng(seed)
    X=bits*INPUT_SCALE
    vals=torch_eval(net,X)
    gap=vals['logits'][:,1]-vals['logits'][:,0]
    pos=np.flatnonzero(gap>=0); neg=np.flatnonzero(gap<0)
    n=number
    picked=[]
    for ids in (pos,neg):
        if len(ids): picked.extend(rng.choice(ids,size=min(n//4,len(ids)),replace=False).tolist())
    # Boundary cases on BOTH sides of the threshold.
    for ix in np.argsort(np.abs(gap)):
        if len(picked)>=3*n//4:break
        if ix not in picked:picked.append(int(ix))
    # Random rest, no chosen clause ordering, no human label.
    rem=np.setdiff1d(np.arange(len(bits)),np.asarray(picked,dtype=int))
    if len(picked)<min(n,len(bits)):
        picked.extend(rng.choice(rem,size=min(n-len(picked),len(rem)),replace=False).tolist())
    rng.shuffle(picked)
    return np.asarray(picked,dtype=np.int64)[:n]

def gap_on_bits(net,bits):
    a=torch_eval(net,np.asarray(bits,dtype=np.float32)*INPUT_SCALE)['logits']
    return a[:,1]-a[:,0]

def input_toggle_interventions(net,probe_bits,seed,how_many):
    rng=np.random.default_rng(seed)
    pairs=[];seen=set()
    for _ in range(1000):
        i=int(rng.integers(0,len(probe_bits)));var=int(rng.integers(0,N_VARS))
        if (i,var) in seen:continue
        seen.add((i,var))
        before=np.asarray(probe_bits[i],dtype=np.float32)
        after=before.copy();after[var]=1-after[var]
        pairs.append((i,var,before,after))
        if len(pairs)>=how_many:break
    xb=np.array([v[2] for v in pairs]);xa=np.array([v[3] for v in pairs])
    gb=gap_on_bits(net,xb);ga=gap_on_bits(net,xa)
    return [dict(case=int(i),flipped=f'x{v}',input_before=b.astype(int).tolist(),input_after=a.astype(int).tolist(),
                 gap_before=float(g0),gap_after=float(g1),gap_change=float(g1-g0))
            for (i,v,b,a),g0,g1 in zip(pairs,gb,ga)]

def feature_ablation_interventions(net, maps, ex, how_many):
    """Counterfactual zeroing first-layer POS SAE features in reconstruction.
    Baseline is the same SAE-reconstructed state, not the original hidden state.
    This approximates causal influence, contingent on reconstruction fidelity.
    """
    p=maps['p']['L1_POS'];w=maps['w'];W2,b2,W3,b3=[w[k] for k in ('W2','b2','W3','b3')]
    z=ex['z_L1_POS']; out=[]
    # Select significant ACTIVE codes rather than arbitrary labels.
    pairs=sorted([(float(z[i,k]),i,k) for i in range(len(z)) for k in range(z.shape[1]) if z[i,k]>0],reverse=True)
    for val,i,k in pairs[:how_many]:
        zorig=z[i].copy(); zabl=zorig.copy();zabl[k]=0.
        hbase=p['P']@zorig+p['d']; hnew=p['P']@zabl+p['d']
        gb=W3@np.maximum(W2@hbase+b2,0)+b3
        ga=W3@np.maximum(W2@hnew+b2,0)+b3
        out.append(dict(case=int(i),feature=f'L1_POS_{k:02d}',feature_value=float(val),
                        sae_reconstructed_gap_before=float(gb[1]-gb[0]),
                        sae_reconstructed_gap_after=float(ga[1]-ga[0]),
                        delta_gap=float((ga[1]-ga[0])-(gb[1]-gb[0]))))
    return out

# %% CELL 5 -- EXPORT BLINDED F_i PACKS AND PRIVATE SCORE KEYS

def serial(obj):
    if isinstance(obj,(np.integer,)):return int(obj)
    if isinstance(obj,(np.floating,)):return float(obj)
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,(Path,)):return str(obj)
    raise TypeError(type(obj).__name__)

def jwrite(path,item):
    Path(path).write_text(json.dumps(item,indent=2,default=serial),encoding='utf-8')

def csv_matrix(path,M,rowprefix,colprefix):
    M=np.asarray(M)
    with open(path,'w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['row/col']+[f'{colprefix}{i}' for i in range(M.shape[1])])
        for j,row in enumerate(M):wr.writerow([f'{rowprefix}{j}']+[f'{float(v):.7g}' for v in row])

def write_jsonlines(path,items):
    with open(path,'w',encoding='utf-8') as f:
        for item in items:f.write(json.dumps(item,default=serial)+'\n')

def zip_folder(base,zipname):
    with zipfile.ZipFile(zipname,'w',zipfile.ZIP_DEFLATED) as z:
        for p in Path(base).rglob('*'):
            if p.is_file():z.write(p,arcname=str(p.relative_to(base)))

def top_edges(row,columns,top=TOP_EDGES_PER_ROW,minimum=0.01):
    inds=np.argsort(-np.abs(row))[:top]
    return [{'source':columns[int(k)],'weight':round(float(row[k]),5)} for k in inds if abs(row[k])>minimum]

def build_brief(maps,ex,local,metrics,max_cases=N_VERBOSE_TRACES):
    k=K_STREAM
    f1labels=[f'L1_POS_{i:02d}' for i in range(k)]+[f'L1_NEG_{i:02d}' for i in range(k)]
    f2labels=[f'L2_POS_{i:02d}' for i in range(k)]+[f'L2_NEG_{i:02d}' for i in range(k)]
    lines=['# Blinded feature-space computation report',
           '', 'These matrices encode a learned 8→8→8→2 ReLU network for an UNKNOWN DNF.',
           'The DNF clauses and all ground-truth labels are deliberately withheld.',
           'The following are model observations, not Boolean supervision.',
           '', '## Interpretation of rows and columns',
           '- `F1`: 2K feature rows (L1_POS, L1_NEG) × x0..x7 columns.',
           '- `F2`: 2K feature rows (L2_POS, L2_NEG) × L1_POS/L1_NEG columns.',
           '- `C3`: 2 logits × L2_POS/L2_NEG features; NEG-to-output zeros are intentional.',
           '- `bF1`, `bF2`, `bC3`: affine offsets for the ungated virtual maps.',
           '- `F1_x`, `F2_x` with `b1_x`, `b2_x` are input-dependent gated affine maps.',
           '- `D` is SAE encoder; `P` is learned decoder (approximate D^-1, not matrix inverse).',
           '- `TopK(ReLU(D·state+encoder_bias))` is the SAE nonlinearity.',
           '- `L1_NEG` codes describe suppressed neurons; downstream layer sees only L1_POS.',
           '- The map `F2` uses learned L1_POS decoder; reconstruction error affects accuracy.',
           '', '## Diagnostics (compare virtual computation against actual trained network)',
           '```json',json.dumps({k:round(v,7) for k,v in metrics.items()},indent=2), '```',
           '', '## Largest ungated connections',
           'Rows not shown here are still in `matrices/F1.csv` and `matrices/F2.csv`.', '']
    for name,M,rlabs,clabs in [('F1',maps['F1'],f1labels,[f'x{i}' for i in range(N_VARS)]),
                                ('F2',maps['F2'],f2labels,f1labels)]:
        lines.append(f'### {name}')
        # Avoid thousands of virtually zero rows; all present in CSV.
        ranked=np.argsort(-np.max(np.abs(M),axis=1))
        for j in ranked[:min(24,len(ranked))]:
            lines.append(f'- {rlabs[j]}: '+', '.join(f"{d['source']}:{d['weight']:+.3g}" for d in top_edges(M[j],clabs)))
        lines.append('')
    lines += ['## Execution traces with gated contributions',
              'These examples are a subset of all traces in executions.jsonl. They are **not** a full truth table.', '']
    for i in range(min(len(ex['x']),max_cases)):
        x=(ex['x'][i]/INPUT_SCALE).round().astype(int)
        lines.append(f"### Example {i:03d}: x={x.tolist()} predicted_gap={ex['gap'][i]:+.4f}")
        for lab,z,Fx,bias,cols in [('L1',ex['z1'][i],local['F1_x'][i],local['b1_x'][i],[f'x{i}' for i in range(N_VARS)]),
                                    ('L2',ex['z2'][i],local['F2_x'][i],local['b2_x'][i],f1labels)]:
            labels=f1labels if lab=='L1' else f2labels
            active=np.flatnonzero(z>1e-7)
            active=sorted(active,key=lambda j:-z[j])[:min(8,len(active))]
            lines.append(f'- Active {lab} features (top {len(active)}):')
            for j in active:
                ins=x*INPUT_SCALE if lab=='L1' else ex['z1'][i]
                contrib=Fx[j]*ins
                inds=np.argsort(-np.abs(contrib))[:4]
                terms=', '.join(f'{cols[l]}:{contrib[l]:+.3f}' for l in inds if abs(contrib[l])>.0001)
                lines.append(f'  - {labels[j]}={z[j]:.3f}; gated bias={bias[j]:+.3f}; contributions=[{terms}]')
        lines.append('')
    lines += ['## What Astra should return',
              'A JSON object with keys `clauses` (a list of lists of literals), `confidence`, and `evidence`.',
              'Also give a causal feature-level explanation and specify uncertainty.',
              'Interpret the DNF from the CIRCUIT; do not assume samples determine a unique formula.',
              'Never claim the ungated F map is the exact end-to-end nonlinear computation.']
    return '\n'.join(lines)+'\n'

def save_blind_pack(run_dir,net,saes,maps,ex,local,metrics,probe_bits,truth_bits,truth_y,clauses,train_info,edge_audit=None):
    blind=run_dir/'BLIND_FOR_ASTRA'; private=run_dir/'PRIVATE_DO_NOT_SEND';
    blind.mkdir(parents=True,exist_ok=True);private.mkdir(parents=True,exist_ok=True)
    (blind/'matrices').mkdir(exist_ok=True)
    # No ground truth clauses, label vectors, clause-associated feature naming,
    # clause-ordered axes, or target DNF text is written into BLIND_FOR_ASTRA.
    f1labels=[f'L1_POS_{i:02d}' for i in range(K_STREAM)]+[f'L1_NEG_{i:02d}' for i in range(K_STREAM)]
    f2labels=[f'L2_POS_{i:02d}' for i in range(K_STREAM)]+[f'L2_NEG_{i:02d}' for i in range(K_STREAM)]
    csv_matrix(blind/'matrices'/'F1.csv',maps['F1'],'L1_feature_','x')
    csv_matrix(blind/'matrices'/'F2.csv',maps['F2'],'L2_feature_','L1_feature_')
    csv_matrix(blind/'matrices'/'C3.csv',maps['C3'],'logit_','L2_feature_')
    param_public={name:{key:val for key,val in v.items()} for name,v in maps['p'].items()}
    jwrite(blind/'feature_parameters_and_biases.json',dict(
        N_VARS=N_VARS,INPUT_SCALE=INPUT_SCALE,K_STREAM=K_STREAM,SAE_TOPK=SAE_TOPK,
        weight_shapes={key:list(maps[key].shape) for key in ['F1','F2','C3']},
        nonlinearities=['network ReLU on u1 and u2', 'SAE ReLU then TopK'],
        feature_streams=['L1_POS','L1_NEG','L2_POS','L2_NEG'],
        D_and_P=param_public,bF1=maps['bF1'],bF2=maps['bF2'],bC3=maps['bC3'],
        # Raw hidden W,b are intentionally NOT exported; only feature-coordinate maps and biases.
        source_note='D and P are trained encoder/decoder, not exact inverses.'))
    np.savez_compressed(blind/'all_matrices.npz',**{key:maps[key] for key in
                             ['F1','F2','C3','bF1','bF2','bC3','F_total','b_total']})
    # A small sample of executions, no truth labels, exact logits of trained network allowed.
    tracelist=[]
    fields=['u1','h1','u2','h2','logits','gap','pred','z1','z2','m1','m2']
    fields+= [f'{typ}_{tag}' for tag in ('L1_POS','L1_NEG','L2_POS','L2_NEG') for typ in ('z','raw','gate')]
    for i in range(len(ex['x'])):
        trace={'case':i,'x_bits':probe_bits[i].astype(int).tolist()}
        for key in fields:trace[key]=serial(ex[key][i]) if isinstance(ex[key][i],np.ndarray) else serial(np.asarray(ex[key][i]))
        tracelist.append(trace)
    write_jsonlines(blind/'executions.jsonl',tracelist)
    # Contains the FULL per-execution gated Fi + projected bias, not just selected top edges.
    np.savez_compressed(blind/'gated_maps_by_execution.npz',
                        x_bits=probe_bits.astype(np.int8),z1=ex['z1'],z2=ex['z2'],
                        F1_x=local['F1_x'],b1_x=local['b1_x'],
                        F2_x=local['F2_x'],b2_x=local['b2_x'],
                        u1=ex['u1'],u2=ex['u2'],m1=ex['m1'],m2=ex['m2'])
    toggle=input_toggle_interventions(net,probe_bits,SEED+999,N_TOGGLE_EXPERIMENTS)
    ablate=feature_ablation_interventions(net,maps,ex,N_FEATURE_INTERVENTIONS)
    write_jsonlines(blind/'input_bit_flip_interventions.jsonl',toggle)
    write_jsonlines(blind/'sae_feature_ablation_interventions.jsonl',ablate)
    jwrite(blind/'fidelity_diagnostics.json',dict(metrics=metrics,
        model_truth_table_accuracy=train_info['truth_accuracy'],
        note='Model accuracy is disclosed, not labels or truth clauses. SAE decoders are approximate.'))
    (blind/'COMPACT_README_AND_TRACES.md').write_text(build_brief(maps,ex,local,metrics),encoding='utf-8')
    prompt="""You are analyzing a blinded DNF computation experiment. Your ONLY evidence is the content of this BLIND_FOR_ASTRA archive. Do not inspect the Colab notebook, private answer key, or any prior conversation that specifies the DNF.

Goal: infer a minimal Boolean DNF over x0..x{n} (bit values 0 or 1) implemented by the trained ReLU MLP. Literals may be positive (x3) or negated (~x3). Recover clauses and give a causal feature-level account.

First inspect COMPACT_README_AND_TRACES.md, feature_parameters_and_biases.json, F1.csv/F2.csv/C3.csv, gated_maps_by_execution.npz (if Python is available), and the execution/intervention JSONL files.

Mathematical conventions:
 u1=W1 x+b1, h1=ReLU(u1), u2=W2 h1+b2, h2=ReLU(u2), logits=W3 h2+b3.
 D=SAE encoder rows; P=SAE decoder columns (learned inverse approximation).
 z_stream=TopK(ReLU(D stream + e)); stream=ReLU(u) for POS or ReLU(-u) for NEG.
 F1=[D1pos W1; -D1neg W1]; F2=[D2pos W2 P1pos, zeros; -D2neg W2 P1pos, zeros].
 C3=[W3 P2pos, zeros]. Ungated F omit ReLU/TopK gates. Per-case F1_x,F2_x and b1_x,b2_x include the observed gates. F1_x is exact for z1; F2_x relies on approximate SAE reconstruction and may have errors. Large weights alone do not prove causality.

Return (1) your best DNF formula, (2) which L1 and L2 features and feature-space edges implement each clause or OR, (3) which observations and ablations support it, (4) plausible alternatives and ambiguities, and (5) a machine-readable last line with ONLY one JSON object of form {"clauses": [], "confidence": 0.0}.

Do not assume the input/output examples enumerate all cases. Do not infer labels from the unseen answer key. No ground-truth target is included here.
""".replace('{n}',str(N_VARS-1))
    (blind/'ASTRA_PROMPT.md').write_text(prompt,encoding='utf-8')
    # Private ground truth and full truth table: NEVER in blind ZIP.
    jwrite(private/'ANSWER_KEY.json',dict(clauses=clauses,N_VARS=N_VARS,INPUT_SCALE=INPUT_SCALE,
            all_bits=truth_bits.astype(int),true_labels=truth_y,train_info=train_info))
    np.savez_compressed(private/'full_truth_table_for_scoring.npz',bits=truth_bits.astype(np.int8),target=truth_y,
                      model_pred=torch_eval(net,truth_bits*INPUT_SCALE)['logits'].argmax(1))
    # Store original network here only, not in blind package.
    torch.save(net.state_dict(),private/'trained_mlp_weights.pt')
    jwrite(private/'original_W_and_b.json',maps['w'])
    zip_folder(blind,run_dir/'BLIND_FOR_ASTRA.zip')
    if edge_audit is not None:
        jwrite(private/'feature_edge_audit.json', edge_audit)
    zip_folder(private,run_dir/'PRIVATE_DO_NOT_SEND.zip')
    if EXPORT_ABLATIONS:
        # Matrix-only and activations-only controls; no DNF or label leakage.
        for tag,excludes in [('FI_ONLY',{'executions.jsonl','gated_maps_by_execution.npz',
                                        'input_bit_flip_interventions.jsonl','sae_feature_ablation_interventions.jsonl',
                                        'COMPACT_README_AND_TRACES.md'}),
                              ('TRACES_ONLY',{'all_matrices.npz','feature_parameters_and_biases.json',
                                              'gated_maps_by_execution.npz','COMPACT_README_AND_TRACES.md'})]:
            ab=run_dir/f'{tag}_pack';ab.mkdir(exist_ok=True)
            for f in blind.rglob('*'):
                if not f.is_file():continue
                rel=f.relative_to(blind)
                if f.name in excludes:continue
                if f.name=='ASTRA_PROMPT.md':continue
                if tag=='TRACES_ONLY' and rel.parts[0]=='matrices':continue
                to=ab/rel;to.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,to)
            instruction=('Use ONLY the feature-space matrices and biases (no observed activations).'
                         if tag=='FI_ONLY' else 'Use ONLY example traces and interventions (no Fi matrices).')
            (ab/'ABLATION_INSTRUCTION.txt').write_text(
                instruction+'\nInfer the unknown DNF; return your formula as lists of positive/negated x variables.\n'
                +'Do not inspect other ZIPs while performing this control.\n',encoding='utf-8')
            zip_folder(ab,run_dir/f'{tag}.zip')
    return blind,private

# %% PRIVATE FEATURE DEPENDENCY AUDIT
from scipy.linalg import null_space, qr
from scipy.optimize import linear_sum_assignment


def _clause_correlation(codes, labels):
    def unit_columns(values):
        centered = values - values.mean(axis=0)
        norm = np.linalg.norm(centered, axis=0)
        varying = (np.ptp(values, axis=0) > 0) & (norm > 0)
        return np.divide(centered, norm, out=np.zeros_like(centered), where=varying)
    return np.clip(unit_columns(codes).T @ unit_columns(labels), -1., 1.)


def _fit_clause_matches(scores):
    """Match distinct axes on fit rows. Unavailable/uninformative clauses get -1."""
    feature, clause = linear_sum_assignment(-np.abs(scores))
    chosen = np.full(scores.shape[1], -1, dtype=int)
    valid = np.abs(scores[feature, clause]) > 1e-12
    chosen[clause[valid]] = feature[valid]
    return chosen


def _clause_basis(codes, labels):
    """Supervised orthogonal alignment using only the fit rows and their clause labels."""
    width = codes.shape[1]
    if not width:
        return np.eye(0)
    centered = labels - labels.mean(axis=0)
    lengths = np.linalg.norm(centered, axis=0)
    centered = np.divide(centered, lengths, out=np.zeros_like(centered), where=lengths > 0)
    design = codes - codes.mean(axis=0)
    gram = design.T @ design + (0.01 * len(design)) * np.eye(width)
    directions = np.linalg.solve(gram, design.T @ centered)
    lengths = np.linalg.norm(directions, axis=0)
    cross = np.divide(directions, lengths, out=np.zeros_like(directions), where=lengths > 0)

    # Only linearly independent clause directions can supply distinct aligned axes.
    rank = np.linalg.matrix_rank(cross)
    if not rank:
        return np.eye(width)
    _, _, pivots = qr(cross, pivoting=True, mode="economic")
    left, _, right = np.linalg.svd(cross[:, pivots[:rank]], full_matrices=False)
    clause_axes = left @ right
    return np.column_stack((clause_axes, null_space(clause_axes.T)))


def _audit_bases(values, labels, fit, test, rng, rotations):
    # Constant coordinates carry no varying input. Their contribution, including
    # gate-dependent constants, remains in the common affine offset for every basis.
    varying = np.ptp(values, axis=0) > 0
    scale = np.sqrt(np.mean(values[fit][:, varying] ** 2, axis=0))
    scale[scale == 0] = 1.  # coordinates first encountered on evaluation rows remain invertible
    codes = values[:, varying] / scale  # RMS normalization preserves activation zeros.
    width = len(scale)
    eye = np.eye(width)
    bases = {
        "SAE": eye,
        "signed_permutation": eye[:, rng.permutation(width)] * rng.choice([-1, 1], size=width),
        "clause_fit": _clause_basis(codes[fit], labels[fit]),
    }
    for i in range(rotations):
        q, r = np.linalg.qr(rng.normal(size=(width, width)))
        bases[f"rotation_{i+1:02d}"] = q * np.where(np.diag(r) >= 0, 1, -1)
    variants = {}
    for name, basis in bases.items():
        transformed = codes @ basis
        fit_corr = _clause_correlation(transformed[fit], labels[fit])
        test_corr = _clause_correlation(transformed[test], labels[test])
        chosen = _fit_clause_matches(fit_corr)
        if name == "signed_permutation" and width:
            # Honor the same tie-breaking as the native dictionary under a relabeling.
            native = variants["SAE"]["matched_axes"]
            chosen = np.where(native >= 0, np.abs(basis).argmax(axis=1)[np.maximum(native, 0)], -1)
        valid = np.flatnonzero(chosen >= 0)
        rows = chosen[valid]
        scores = np.zeros(labels.shape[1])
        scores[valid] = test_corr[rows, valid] * np.sign(fit_corr[rows, valid])
        variants[name] = dict(basis=basis, codes=transformed, by_clause=scores.tolist(), matched_axes=chosen)
    return varying, scale, variants


def _direct_map_audit(blocks, z, basis_info):
    """Accumulate contribution energy for each target/parent across the truth table."""
    varying, scale, variants = basis_info
    totals = {}
    for sl, maps_block in blocks:
        weights = maps_block[..., varying] * scale
        source = z[sl][:, varying] / scale
        if weights.ndim == 2:
            reference = source @ weights.T
        else:
            reference = np.einsum('boi,bi->bo', weights, source)
        for name, variant in variants.items():
            rotated = weights @ variant['basis']
            terms = rotated * variant['codes'][sl, None, :]
            mismatch = np.abs(terms.sum(axis=-1) - reference)
            if not np.allclose(terms.sum(axis=-1), reference, rtol=1e-9, atol=1e-9):
                raise AssertionError(f"{name} changed the map output under re-expression")
            rms_sum = np.square(terms).sum(axis=0)
            peak_weight = np.abs(rotated) if rotated.ndim == 2 else np.max(np.abs(rotated), axis=0)
            if name not in totals:
                totals[name] = [rms_sum, float(mismatch.max()), peak_weight]
            else:
                totals[name][0] += rms_sum
                totals[name][1] = max(totals[name][1], float(mismatch.max()))
                np.maximum(totals[name][2], peak_weight, out=totals[name][2])

    results = {}
    for name, (energy, max_drift, peak_weight) in totals.items():
        # 64-bit roundoff tolerance only. No coefficient is removed from a model.
        amplitude = np.sqrt(energy / len(z))
        peak = amplitude.max(axis=1, keepdims=True, initial=0.)
        edge_counts = (amplitude > 1e-12 * peak).sum(axis=1)
        row_peak_weight = peak_weight.max(axis=1, keepdims=True, initial=0.)
        wire_counts = (peak_weight > 1e-12 * row_peak_weight).sum(axis=1)
        mass = energy.sum(axis=1, keepdims=True)
        p = np.divide(energy, mass, out=np.zeros_like(energy), where=mass > 0)
        logp = np.log(p, out=np.zeros_like(p), where=p > 0)
        fanin = np.where(mass[:, 0] > 0, np.exp(-np.sum(p * logp, axis=1)), 0.)
        r = variants[name]['by_clause']
        results[name] = dict(realized_edges=int(edge_counts.sum()),
                             edges_per_output=edge_counts.tolist(),
                             coefficient_edges=int(wire_counts.sum()),
                             coefficient_edges_per_output=wire_counts.tolist(),
                             effective_fanin_mean=float(fanin.mean()),
                             effective_fanin_mean_active=float(fanin[mass[:,0] > 0].mean()) if np.any(mass > 0) else 0.,
                             effective_fanin_per_output=fanin.tolist(),
                             clause_score=float(np.mean(r)), clause_r_per_term=r,
                             matched_axes=variants[name]['matched_axes'].tolist(),
                             max_abs_map_drift=max_drift)
    return results


def direct_edge_audit(bits, clauses, executions, maps, seed, rotations=12):
    """Private, direct comparison of layerwise input bases with fixed output coordinates."""
    if rotations < 1 or len(bits) < 4:
        raise ValueError('Use at least one rotation and four input assignments.')
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(bits))
    fit, test = np.array_split(order, 2)
    truth = np.column_stack([dnf_y(bits, [term]) for term in clauses]).astype(float)
    z1 = np.asarray(executions['z_L1_POS'], dtype=np.float64)
    z2 = np.asarray(executions['z_L2_POS'], dtype=np.float64)
    basis1 = _audit_bases(z1, truth, fit, test, rng, rotations)
    basis2 = _audit_bases(z2, truth, fit, test, rng, rotations)
    splits = [slice(start, min(start + 64, len(bits))) for start in range(0, len(bits), 64)]
    c2 = maps['w']['W2'] @ maps['p']['L1_POS']['P']
    c3 = maps['C3'][:, :z2.shape[1]]
    w_logits = executions['logits']
    logits = z2 @ c3.T + maps['bC3']
    gated_logits = np.empty(w_logits.shape, dtype=np.float64)

    b2 = maps['w']['W2'] @ maps['p']['L1_POS']['d'] + maps['w']['b2']
    h2_from_c2 = np.maximum(z1 @ c2.T + b2, 0.)
    c2_logits = h2_from_c2 @ maps['w']['W3'].T + maps['w']['b3']

    def feature_blocks():
        for sl in splits:
            ex = {key: value[sl] for key, value in executions.items()}
            gated = gated_maps(ex, maps)
            layer_map = gated['F2_x'][:, :, :z1.shape[1]]
            target = np.einsum('boi,bi->bo', layer_map, z1[sl]) + gated['b2_x']
            gated_logits[sl] = target @ maps['C3'].T + maps['bC3']
            yield sl, layer_map

    measured = {
        'C2_to_neuron': _direct_map_audit(((sl, c2) for sl in splits), z1, basis1),
        'F2_to_feature_observed_gates': _direct_map_audit(feature_blocks(), z1, basis1),
        'C3_to_logit': _direct_map_audit(((sl, c3) for sl in splits), z2, basis2),
    }
    for table in measured.values():
        native, perm = table['SAE'], table['signed_permutation']
        for metric in ('realized_edges', 'coefficient_edges', 'effective_fanin_per_output', 'clause_score'):
            if not np.allclose(native[metric], perm[metric], rtol=1e-9, atol=1e-9):
                raise AssertionError(f'Signed-permutation invariance failed for {metric}')

    def fidelity(readout):
        return dict(logit_mse=float(np.mean((readout - w_logits) ** 2)),
                    agreement_with_W=float(np.mean(readout.argmax(1) == w_logits.argmax(1))))

    return dict(seed=int(seed), rotations=int(rotations), assignments=len(bits),
                clause_fit_rows=fit.tolist(), clause_eval_rows=test.tolist(),
                varying_pos_atoms_L1=int(basis1[0].sum()), varying_pos_atoms_L2=int(basis2[0].sum()),
                full_truth_fidelity=dict(C2_then_original_output=fidelity(c2_logits),
                                         C3_from_actual_z2=fidelity(logits),
                                         gated_F2_then_C3=fidelity(gated_logits)),
                layers=measured)


def print_edge_summary(report):
    print("Map / input basis             clause r    links    used  eff.parents*")
    for layer, table in report['layers'].items():
        print(layer)
        for name in ['SAE', 'clause_fit', 'random rotation median']:
            rows = ([v for k, v in table.items() if k.startswith('rotation_')]
                    if name == 'random rotation median' else [table[name]])
            metrics = ['clause_score', 'coefficient_edges', 'realized_edges',
                       'effective_fanin_mean_active']
            score, edges, used, fanin = [np.median([r[key] for r in rows]) for key in metrics]
            print(f'  {name:<27} {score:6.3f}  {edges:7g} {used:7g} {fanin:9.2f}')
    print('* Mean over target rows with a varying input contribution.')
    print('Agreement with W on the full truth table:',
          {k: round(v['agreement_with_W'], 5) for k, v in report['full_truth_fidelity'].items()})


def load_saved_dnf_state(blind_pack, private_pack, legacy_topk):
    """Score existing per-DNF exports on their complete truth table."""
    from io import BytesIO
    with zipfile.ZipFile(private_pack) as pack:
        key = json.loads(pack.read('ANSWER_KEY.json'))
        weights = {k: np.asarray(v) for k, v in json.loads(pack.read('original_W_and_b.json')).items()}
        with np.load(BytesIO(pack.read('full_truth_table_for_scoring.npz'))) as table:
            bits = table['bits'].astype(np.float32)
            saved_pred = table['model_pred']
            labels = table['target']
    with zipfile.ZipFile(blind_pack) as pack:
        metadata = json.loads(pack.read('feature_parameters_and_biases.json'))
        probes = [json.loads(row) for row in pack.read('executions.jsonl').splitlines() if row]
        with np.load(BytesIO(pack.read('all_matrices.npz'))) as matrices:
            maps = dict(matrices)
    if key['N_VARS'] != metadata['N_VARS'] or key['INPUT_SCALE'] != metadata['INPUT_SCALE']:
        raise ValueError('The two archives describe different input configurations.')
    np.testing.assert_array_equal(bits, key['all_bits'])
    np.testing.assert_array_equal(labels, dnf_y(bits, key['clauses']))
    params = {name: {k: np.asarray(v) for k, v in stream.items()}
              for name, stream in metadata['D_and_P'].items()}
    maps.update(p=params, w=weights)
    topk = int(metadata.get('SAE_TOPK', legacy_topk))
    if not 1 <= topk <= metadata['K_STREAM']:
        raise ValueError('Check the Top-K setting for this archive.')

    ex = {'x': bits * key['INPUT_SCALE']}
    hidden = ex['x']
    for layer in (1, 2):
        u = hidden @ weights[f'W{layer}'].astype(np.float32).T + weights[f'b{layer}'].astype(np.float32)
        hidden = np.maximum(u, 0)
        ex[f'm{layer}'] = (u > 0).astype(np.int8)
        ex[f'h{layer}'] = hidden
        for sign, stream in ((1, 'POS'), (-1, 'NEG')):
            name = f'L{layer}_{stream}'
            p = params[name]
            raw = np.maximum(sign * u, 0) @ p['D'].astype(np.float32).T + p['e'].astype(np.float32)
            order = np.argsort(-raw, axis=1, kind='stable')
            if topk < raw.shape[1]:
                ordered = np.take_along_axis(raw, order[:, topk-1:topk+1], axis=1)
                if np.any((ordered[:, 0] == ordered[:, 1]) & (ordered[:, 0] > 0)):
                    raise ValueError('Positive Top-K boundary tie. Use the live model for this audit.')
            gate = np.zeros_like(raw, dtype=bool)
            np.put_along_axis(gate, order[:, :topk], True, axis=1)
            gate &= raw > 0
            ex[f'gate_{name}'] = gate.astype(np.int8)
            ex[f'z_{name}'] = raw * gate
    ex['logits'] = hidden @ weights['W3'].astype(np.float32).T + weights['b3'].astype(np.float32)
    np.testing.assert_array_equal(ex['logits'].argmax(1), saved_pred)
    idx = {tuple(b): i for i, b in enumerate(bits)}
    test_ids = [idx[tuple(case['x_bits'])] for case in probes]
    for field in ['logits', *(f'z_{s}' for s in params), *(f'gate_{s}' for s in params)]:
        np.testing.assert_allclose(ex[field][test_ids], [p[field] for p in probes], rtol=2e-5, atol=3e-5,
                                   err_msg='Check that the blind and private packs and Top-K setting match.')
    np.testing.assert_allclose(maps['C3'][:, :metadata['K_STREAM']], weights['W3'] @ params['L2_POS']['P'])
    verification = dict(blind_pack=Path(blind_pack).name, private_pack=Path(private_pack).name,
                        probe_rows=len(probes), topk=topk,
                        model_truth_accuracy=float(np.mean(saved_pred == labels)))
    return bits, key['clauses'], ex, maps, verification


def replay_saved_edge_audit(blind_pack, private_pack, rotations, seed, legacy_topk):
    bits, clauses, ex, maps, verification = load_saved_dnf_state(blind_pack, private_pack, legacy_topk)
    result = direct_edge_audit(bits, clauses, ex, maps, seed, rotations)
    result['archive_verification'] = verification
    return result

# %% MATCHED INPUT SAE EXPERIMENT
def matched_sae_codes(hidden, params, topk):
    """Post-ReLU Top-K encoder. Zero entries at the boundary stay inactive."""
    raw = np.asarray(hidden) @ params["D"].T + params["e"]
    k = min(topk, raw.shape[1])
    if k < 1:
        raise ValueError("topk must be positive")
    indices = np.argpartition(raw, -k, axis=1)[:, -k:]
    gate = np.zeros(raw.shape, dtype=bool)
    np.put_along_axis(gate, indices, True, axis=1)
    return np.where(gate, np.maximum(raw, 0), 0)


def _matched_sae_loss_grad(batch, params, topk, coherence, sparsity):
    codes = matched_sae_codes(batch, params, topk)
    residual = codes @ params["P"].T + params["d"] - batch
    rec_grad = residual * (2.0 / residual.size)
    raw_grad = (rec_grad @ params["P"] + sparsity / codes.size) * (codes > 0)

    decoder = params["P"]
    norms = np.linalg.norm(decoder, axis=0, keepdims=True)
    denom = np.maximum(norms, 1e-12)
    unit = decoder / denom
    offdiag = unit.T @ unit
    offdiag.flat[::offdiag.shape[0]+1] -= 1
    unit_grad = (4.0 * coherence / offdiag.size) * (unit @ offdiag)
    radial = unit * np.sum(unit * unit_grad, axis=0, keepdims=True)
    decoder_grad = (unit_grad - np.where(norms > 1e-12, radial, 0)) / denom
    grads = dict(D=raw_grad.T @ batch, e=raw_grad.sum(axis=0),
                 P=rec_grad.T @ codes + decoder_grad, d=rec_grad.sum(axis=0))
    loss = np.mean(residual ** 2) + coherence * np.mean(offdiag ** 2) + sparsity * codes.mean()
    return loss, grads


def train_matched_input_sae(hidden_train, seed, width=32, topk=8, steps=600,
                            batch_size=256, lr=.002, coherence=.01, sparsity=.0003):
    """Fit an independent input SAE using the existing notebook's unlabeled objective and Adam."""
    values = np.asarray(hidden_train, dtype=np.float32)
    if values.ndim != 2 or min(values.shape) == 0 or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite training activations")
    if width < 1 or not 1 <= topk <= width or steps < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("Invalid fit parameters")
    init_rng, batch_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    dims = values.shape[1]
    params = dict(D=init_rng.normal(0, .12, (width, dims)).astype(np.float32),
                  e=np.zeros(width, dtype=np.float32),
                  P=init_rng.normal(0, .12, (dims, width)).astype(np.float32),
                  d=np.zeros(dims, dtype=np.float32))
    first = {k: np.zeros_like(p) for k, p in params.items()}
    second = {k: np.zeros_like(p) for k, p in params.items()}
    n_batch = min(len(values), batch_size)
    for step in range(1, steps + 1):
        rows = batch_rng.integers(0, len(values), size=n_batch)
        _, grads = _matched_sae_loss_grad(values[rows], params, topk, coherence, sparsity)
        for key, grad in grads.items():
            first[key] *= .9
            first[key] += .1 * grad
            second[key] *= .999
            second[key] += .001 * grad ** 2
            numerator = first[key] / (1 - .9 ** step)
            denominator = np.sqrt(second[key] / (1 - .999 ** step)) + 1e-8
            params[key] -= lr * numerator / denominator
    return params


def matched_trial_metrics(bits, clauses, h1, ex, maps, codes, decoder, decoder_bias, fit_ids, test_ids):
    """Score one input SAE with the original network, output axes and observed output gates fixed."""
    z = np.asarray(codes, dtype=np.float64)
    h1 = np.asarray(h1, dtype=np.float64)
    decoder = np.asarray(decoder, dtype=np.float64)
    decoder_bias = np.asarray(decoder_bias, dtype=np.float64)
    fit, test = np.asarray(fit_ids), np.asarray(test_ids)
    if fit.size == 0 or test.size == 0 or np.intersect1d(fit, test).size:
        raise ValueError('Fit and evaluation rows must be nonempty and disjoint.')
    if z.shape[0] != len(bits) or decoder.shape != (h1.shape[1], z.shape[1]):
        raise ValueError('Code and decoder dimensions must match the inputs and hidden layer.')

    clause_truth = np.column_stack([dnf_y(bits, [term]) for term in clauses])
    train_r = _clause_correlation(z[fit], clause_truth[fit])
    test_r = _clause_correlation(z[test], clause_truth[test])
    matched = _fit_clause_matches(train_r)
    matched_clauses = np.flatnonzero(matched >= 0)
    matched_features = matched[matched_clauses]
    scores = np.zeros(len(clauses))
    scores[matched_clauses] = (np.sign(train_r[matched_features, matched_clauses])
                               * test_r[matched_features, matched_clauses])

    # Use the same support tolerance and effective-parent measure as the existing edge audit.
    varying = np.ptp(z, axis=0) > 0
    scale = np.sqrt(np.mean(z[fit][:, varying] ** 2, axis=0))
    scale[scale == 0] = 1.
    native = dict(codes=z[:, varying] / scale, basis=np.eye(scale.size),
                  by_clause=scores.tolist(), matched_axes=matched)
    basis = varying, scale, {'SAE': native}
    w, p = maps['w'], maps['p']
    c2 = w['W2'] @ decoder
    c2_result = _direct_map_audit([(slice(None), c2)], z, basis)['SAE']

    # C2 fidelity reruns the actual W2, ReLU and W3 on the reconstruction. Gate changes count.
    reconstructed = z @ decoder.T + decoder_bias
    u2 = reconstructed @ w['W2'].T + w['b2']
    logits = np.maximum(u2, 0.) @ w['W3'].T + w['b3']
    teacher = np.asarray(ex['logits'], dtype=np.float64)
    teacher_pred = teacher.argmax(axis=1)
    gated_logits = np.empty_like(teacher)
    original_m2 = np.asarray(ex['m2'], dtype=bool)
    fixed_outputs = np.r_[np.any(ex['gate_L2_POS'], axis=0), np.any(ex['gate_L2_NEG'], axis=0)]
    fixed_count = int(fixed_outputs.sum())

    def f2_blocks():
        for start in range(0, len(bits), 64):
            sl = slice(start, min(start + 64, len(bits)))
            weights_by_sign, outputs_by_sign = [], []
            for sign, name, masks in [(1., 'L2_POS', original_m2[sl]), (-1., 'L2_NEG', ~original_m2[sl])]:
                # The feature graph conditions on the frozen teacher's neuron and SAE gates.
                # Every candidate maps into the same target features on the same assignments.
                encoder = p[name]['D']
                gate = ex['gate_' + name][sl]
                slope = (sign * encoder[None, :, :]) * masks[:, None, :]
                weights_by_sign.append((slope @ c2) * gate[:, :, None])
                outputs_by_sign.append(gate * ((sign * u2[sl] * masks) @ encoder.T + p[name]['e']))
            fixed_codes = np.concatenate(outputs_by_sign, axis=1)
            gated_logits[sl] = fixed_codes @ maps['C3'].T + maps['bC3']
            yield sl, np.concatenate(weights_by_sign, axis=1)

    f2_result = _direct_map_audit(f2_blocks(), z, basis)['SAE']

    def nrmse(predicted, reference):
        # Relative Frobenius error, with absolute RMS for an entirely zero reference.
        rms = float(np.sqrt(np.mean(reference ** 2)))
        return float(np.sqrt(np.mean((predicted - reference) ** 2))) / (rms or 1.)

    is_on = z > 0.
    return dict(clause_score=float(scores.mean()), clause_scores=scores.tolist(),
                matched_axes=matched.tolist(), live_sources=int(is_on.any(axis=0).sum()),
                varying_sources=int(varying.sum()), mean_active=float(is_on.sum(axis=1).mean()),
                firing_rates=np.sort(is_on.mean(axis=0)).tolist(),
                teacher_errors=int(np.count_nonzero(logits.argmax(1) != teacher_pred)),
                logit_nrmse=nrmse(logits, teacher), reconstruction_nrmse=nrmse(reconstructed, h1),
                gated_teacher_errors=int(np.count_nonzero(gated_logits.argmax(1) != teacher_pred)),
                gated_logit_nrmse=nrmse(gated_logits, teacher),
                f2_used_edges=f2_result['realized_edges'], f2_coefficient_edges=f2_result['coefficient_edges'],
                f2_effective_parents=float(np.sum(f2_result['effective_fanin_per_output']) / max(fixed_count, 1)),
                f2_used_per_output=f2_result['realized_edges'] / max(fixed_count, 1),
                fixed_output_count=fixed_count,
                c2_used_edges=c2_result['realized_edges'], c2_coefficient_edges=c2_result['coefficient_edges'],
                c2_effective_parents=c2_result['effective_fanin_mean_active'])


from scipy.stats import binomtest


def matched_sae_comparison(trials, bootstrap_seed=42017):
    """Compare independent SAE seeds for one frozen network and one fixed output dictionary.

    Split by the median held-out clause score, discard ties at that median, and
    use only activity and fidelity to choose pairs. Outcomes are read after matching.
    A negative high-minus-low edge difference favors the hypothesis.
    """
    if not trials:
        raise ValueError('At least one completed SAE trial is required.')
    trials = sorted(trials, key=lambda row: row['seed'])
    seeds = [int(row['seed']) for row in trials]
    if len(set(seeds)) != len(seeds):
        raise ValueError('Each row must represent a different training seed.')
    matrix = np.asarray([row['firing_rates'] for row in trials], dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] == 0 or not np.isfinite(matrix).all():
        raise ValueError('Provide a finite vector of firing probabilities for every SAE.')
    if np.any((matrix < 0) | (matrix > 1)):
        raise ValueError('Firing probabilities must lie in [0, 1].')
    rates = np.sort(matrix, axis=1)
    columns = (
        'clause_score', 'mean_active', 'logit_nrmse', 'live_sources', 'teacher_errors',
        'gated_logit_nrmse', 'gated_teacher_errors', 'reconstruction_nrmse',
        'f2_used_edges', 'f2_coefficient_edges', 'f2_effective_parents',
        'c2_used_edges', 'c2_coefficient_edges', 'c2_effective_parents',
    )
    x = {name: np.array([row[name] for row in trials], dtype=float) for name in columns}
    if not all(np.isfinite(col).all() for col in x.values()):
        raise ValueError('Missing or nonfinite value in the completed trial metrics.')
    if not np.allclose(rates.sum(axis=1), x['mean_active'], rtol=0, atol=1e-6):
        raise ValueError('Firing rates and mean active counts must describe the same inputs.')
    median = float(np.median(x['clause_score']))
    high = np.flatnonzero(x['clause_score'] > median)
    low = np.flatnonzero(x['clause_score'] < median)

    def compare(activity_limit, rmse_limit, rate_limit, gate_fidelity=False):
        pairs = []
        eligible_count = 0
        if len(high) and len(low):
            def gaps(key):
                return np.abs(x[key][high, None] - x[key][low])
            activity = gaps('mean_active')
            error = gaps('logit_nrmse')
            rate = np.abs(rates[high, None, :] - rates[low, :]).mean(axis=-1)
            components = [activity / activity_limit, error / rmse_limit, rate / rate_limit]
            eligible = (gaps('live_sources') == 0) & (gaps('teacher_errors') == 0)
            if gate_fidelity:
                eligible &= gaps('gated_teacher_errors') == 0
                components.append(gaps('gated_logit_nrmse') / rmse_limit)
            eligible &= np.max(components, axis=0) <= 1. + 1e-12
            eligible_count = int(eligible.sum())
            # Each real, eligible match costs at most 1. The higher dummy penalty
            # makes maximum cardinality strictly precede minimum total distance.
            dummy = len(high) + 2.
            costs = np.full((len(high), len(low) + len(high)), dummy)
            costs[:, :len(low)] = np.where(eligible, np.mean(components, axis=0), np.inf)
            h_ids, l_ids = linear_sum_assignment(costs)
            for h_idx, l_idx in zip(h_ids, l_ids):
                if l_idx >= len(low):
                    continue
                h, l = high[h_idx], low[l_idx]
                pair = dict(high_seed=seeds[h], low_seed=seeds[l],
                            high_clause_score=float(x['clause_score'][h]),
                            low_clause_score=float(x['clause_score'][l]),
                            live_sources=int(x['live_sources'][h]),
                            teacher_errors=int(x['teacher_errors'][h]),
                            sorted_firing_rate_gap=float(rate[h_idx, l_idx]))
                for name in columns:
                    if name not in ('live_sources', 'teacher_errors'):
                        pair['delta_' + name] = float(x[name][h] - x[name][l])
                pairs.append(pair)

        summary = {}
        endpoints = ('clause_score', 'f2_used_edges', 'f2_coefficient_edges', 'f2_effective_parents',
                     'c2_used_edges', 'c2_coefficient_edges', 'c2_effective_parents',
                     'gated_teacher_errors', 'gated_logit_nrmse', 'reconstruction_nrmse')
        if pairs:
            rng = np.random.default_rng(bootstrap_seed)
            resamples = rng.integers(0, len(pairs), size=(5000, len(pairs)))
            for name in endpoints:
                d = np.array([p['delta_' + name] for p in pairs])
                pos, neg = int((d > 0).sum()), int((d < 0).sum())
                ci = (np.percentile(d[resamples].mean(axis=1), [2.5, 97.5]).tolist()
                      if len(pairs) >= 2 else None)
                summary[name] = dict(mean=float(d.mean()), median=float(np.median(d)),
                                     mean_bootstrap_95=ci, higher=pos, lower=neg,
                                     equal=len(d)-pos-neg)
            # Only the primary endpoint receives an exploratory two-sided sign test.
            primary = summary['f2_used_edges']
            nonzero = primary['higher'] + primary['lower']
            primary['two_sided_sign_p'] = (float(binomtest(primary['lower'], nonzero).pvalue)
                                            if nonzero else None)
        return dict(pairs=pairs, n_pairs=len(pairs), eligible_links=eligible_count, effects=summary,
                    mean_activity_caliper=activity_limit, normalized_logit_rmse_caliper=rmse_limit,
                    sorted_firing_rate_caliper=rate_limit, match_gated_fidelity=gate_fidelity)

    return dict(n_trials=len(trials), median_clause_score=median, n_high=len(high), n_low=len(low),
                n_median_ties=len(trials)-len(high)-len(low),
                primary=compare(.10, .025, .04),
                tighter=compare(.05, .0125, .02),
                both_readouts=compare(.10, .025, .04, gate_fidelity=True))


def matched_replica_teachers(archive_path, split_seed=1743):
    """Load the three 8-bit teachers in the PRE/POST project and fix new L2 targets.

    Each teacher keeps its original learned weights. Its positive and negative L2
    target SAEs are fitted once, on the same unlabeled training half used by its
    candidate L1 dictionaries. A teacher's target coordinates and gates are then
    fixed for all comparisons. The archives supply the complete truth tables.
    """
    from io import BytesIO
    from zipfile import ZipFile
    import json

    with ZipFile(archive_path) as bundle:
        config = json.loads(bundle.read('2_LITERALS/PRIVATE_RUN_CONFIG.json'))['settings']
        model_archive = bundle.read('2_LITERALS_PRIVATE.zip')
    if (config['N_VARS'], config['LITERALS_PER_CLAUSE']) != (8, 2):
        raise ValueError('Expected the 8-bit, two-literal archive')
    names = ['two_clauses', 'three_clauses', 'four_clauses']
    with ZipFile(BytesIO(model_archive)) as models:
        for index, name in enumerate(names):
            case = f'C{index+2}_W2_R01_PRIVATE_DO_NOT_SEND.zip'
            with ZipFile(BytesIO(models.read(case))) as saved:
                answer = json.loads(saved.read('ANSWER_KEY.json'))
                weights = {key: np.asarray(val, dtype=np.float32)
                           for key, val in json.loads(saved.read('original_W_and_b.json')).items()}
                with np.load(BytesIO(saved.read('full_truth_table_for_scoring.npz'))) as truth:
                    bits = truth['bits'].astype(np.float32)
                    true_y = truth['target']
                    saved_pred = truth['model_pred']
            clauses = answer['clauses']
            np.testing.assert_array_equal(bits, answer['all_bits'])
            np.testing.assert_array_equal(dnf_y(bits, clauses), true_y)
            np.testing.assert_array_equal(true_y, answer['true_labels'])
            ex = {'x': bits * config['INPUT_SCALE']}
            hidden = ex['x']
            for layer in (1, 2):
                pre = hidden @ weights[f'W{layer}'].T + weights[f'b{layer}']
                hidden = np.maximum(pre, 0)
                ex[f'u{layer}'] = pre
                ex[f'h{layer}'] = hidden
                ex[f'm{layer}'] = (pre > 0).astype(np.int8)
            ex['logits'] = hidden @ weights['W3'].T + weights['b3']
            ex['pred'] = ex['logits'].argmax(1)
            np.testing.assert_array_equal(ex['pred'], saved_pred)
            np.testing.assert_array_equal(saved_pred, answer['model_pred'])
            fit = np.random.default_rng(split_seed).permutation(len(bits))[:len(bits)//2]
            targets = {}
            for offset, (sign, stream) in enumerate(((1, 'POS'), (-1, 'NEG'))):
                target_seed = 910101 + 10 * index + offset
                target_input = np.maximum(sign * ex['u2'], 0)
                params = train_matched_input_sae(target_input[fit], target_seed)
                code = matched_sae_codes(target_input, params, 8)
                key = 'L2_' + stream
                ex['z_' + key] = code
                ex['gate_' + key] = (code > 0).astype(np.int8)
                targets[key] = {k: v.astype(np.float64) for k,v in params.items()}
            ex['z2'] = np.column_stack([ex['z_L2_POS'], ex['z_L2_NEG']])
            pos = targets['L2_POS']
            readout = weights['W3'] @ pos['P']
            maps = {'w': {k:v.astype(np.float64) for k,v in weights.items()},
                    'p': targets, 'C3': np.column_stack([readout, np.zeros_like(readout)]),
                    'bC3': weights['W3'] @ pos['d'] + weights['b3']}
            yield name, bits, clauses, ex['h1'], ex, maps


def run_matched_dictionary_test(name, bits, clauses, ex, maps, seeds, split_seed=1743):
    """Train independent input dictionaries on one fixed neural network."""
    order = np.random.default_rng(split_seed).permutation(len(bits))
    fit, test = np.array_split(order, 2)
    h1 = ex['h1']
    rows = []
    for seed in seeds:
        model = train_matched_input_sae(h1[fit], seed)
        codes = matched_sae_codes(h1, model, topk=8)
        trial = matched_trial_metrics(bits, clauses, h1, ex, maps, codes,
                                      model['P'], model['d'], fit, test)
        rows.append(dict(seed=int(seed), **trial))
    comparison = matched_sae_comparison(rows)
    print(f"{name}: {len(rows)} SAEs, {comparison['primary']['n_pairs']} matched pairs")
    return dict(name=name, clauses=clauses, split_seed=split_seed, train_ids=fit.tolist(),
                test_ids=test.tolist(), trials=rows, comparison=comparison,
                teacher_accuracy=float(np.mean(ex['logits'].argmax(1) == dnf_y(bits, clauses))))


def _matched_effects_figure(cases):
    """Render the paired effects and uncertainty for the primary matching rule."""
    import io
    from matplotlib.figure import Figure
    shown = [case for case in cases if case['comparison']['primary']['n_pairs']]
    if not shown:
        return None
    labels = {'original': 'Original DNF', 'two_clauses': '2-clause replication',
              'three_clauses': '3-clause replication', 'four_clauses': '4-clause replication'}
    fig = Figure(figsize=(9.4, 2.3 + .51*len(shown)), facecolor='white')
    axes = fig.subplots(1, 2, sharey=True)
    fields = [('f2_used_edges', 'Used feature-to-feature edges'),
              ('f2_effective_parents', 'Effective parents per output')]
    for ax, (field, title) in zip(axes, fields):
        ax.axvline(0, color='#575d64', linewidth=.9, linestyle='--')
        bounds = []
        for i, case in enumerate(shown):
            effect = case['comparison']['primary']['effects'][field]
            mean = effect['mean']
            bounds.append(mean)
            interval = effect['mean_bootstrap_95']
            if interval is not None:
                ax.plot(interval, [i, i], color='#2b6480', linewidth=2.0, solid_capstyle='round')
                bounds.extend(interval)
            ax.scatter(mean, i, s=46, zorder=3, color='#133e56', edgecolors='white', linewidth=.8)
        lim = max(abs(v) for v in bounds) or 1.
        ax.set_xlim(-1.15*lim, 1.15*lim)
        ax.set_title(title, fontsize=11, loc='left', pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e1e6e8', lw=.7)
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color('#b4bfc5')
        ax.tick_params(axis='both', length=0, labelsize=9, pad=5)
    ylabels = [f"{labels.get(c['name'],c['name'])}  ({c['comparison']['primary']['n_pairs']} pairs)" for c in shown]
    axes[0].set_yticks(np.arange(len(shown)), ylabels)
    axes[0].set_ylim(len(shown)-.5, -.5)
    fig.subplots_adjust(left=.30, right=.97, bottom=.22, top=.75, wspace=.16)
    fig.text(.035,.91,'Does stronger clause recovery reduce feature dependencies?',
             fontsize=15, weight='bold', color='#172733')
    fig.text(.035,.84,'Mean difference between higher- and lower-recovery SAEs within matched pairs',
             fontsize=10, color='#425763')
    fig.text(.035,.08,'Negative values indicate fewer dependencies for the higher-recovery SAE. Bars show 95% within-network paired bootstrap intervals.',
             fontsize=8.4, color='#425763')
    data = io.BytesIO()
    fig.savefig(data, format='png', dpi=180)
    return data.getvalue()


def write_matched_results(cases, filename):
    """Store all seeds, pair assignments, effects, and reproduction settings together."""
    import io
    from tempfile import NamedTemporaryFile

    def csv_text(rows):
        if not rows:
            return ''
        buf = io.StringIO(newline='')
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})
        return buf.getvalue()

    trials, pairs, summaries = [], [], []
    methods = ['primary', 'tighter', 'both_readouts']
    for case in cases:
        name = case['name']
        by_seed = {r['seed']:r for r in case['trials']}
        trials.extend(dict(network=name, **r) for r in case['trials'])
        for method in methods:
            result = case['comparison'][method]
            pairs.extend(dict(network=name, matching=method, **p) for p in result['pairs'])
            for endpoint in ('clause_score', 'f2_coefficient_edges', 'f2_used_edges',
                             'f2_effective_parents', 'c2_coefficient_edges', 'c2_effective_parents'):
                values = result['effects'].get(endpoint, {})
                interval = values.get('mean_bootstrap_95') or [None, None]
                def group_mean(key):
                    paired = [by_seed[p[key]][endpoint] for p in result['pairs']]
                    return float(np.mean(paired)) if paired else None
                summaries.append(dict(network=name, matching=method, endpoint=endpoint,
                                      trials=len(by_seed), pairs=result['n_pairs'],
                                      low_mean=group_mean('low_seed'), high_mean=group_mean('high_seed'),
                                      high_minus_low=values.get('mean'), ci_low=interval[0], ci_high=interval[1],
                                      fewer=values.get('lower'), same=values.get('equal'), more=values.get('higher')))
    protocol = {
        'unit': 'A separately initialized, unlabeled L1 POS SAE on a frozen DNF MLP.',
        'training': {'width':32, 'top_k':8, 'steps':600, 'max_batch':256, 'lr':.002,
                     'sparsity':.0003, 'decoder_coherence':.01, 'trainer':'NumPy Adam'},
        'clause_recovery': 'Choose distinct axes and signs on training rows; average their Pearson correlations with the Boolean clauses on the held-out rows.',
        'primary_endpoint': 'Fixed-gate F2 parent/target pairs whose product of weight and input feature is nonzero on at least one input. Support threshold is 1e-12 of row peak for roundoff.',
        'effective_parents': 'Exponentiated entropy of average squared edge contributions per row, averaged over the fixed active targets.',
        'fidelity': 'Recompute W2, ReLU, W3 on each reconstructed h1. Compare predicted classes with W and normalize logit RMSE by the RMS of the teacher logits.',
        'pairs': 'Within each teacher, compare above-median and below-median held-out recovery. Maximize the number of disjoint pairs first, then minimize activity/fidelity distance. Match live inputs and prediction-disagreement counts exactly.',
        'primary_calipers': {'mean_active':.1, 'logit_nrmse':.025, 'mean_absolute_sorted_firing_rate_gap':.04},
        'sensitivity': 'tighter halves all three calipers. both_readouts also matches W disagreement counts and logit NRMSE of the frozen-gate F2 and C3 path.',
        'intervals': '95% percentile bootstrap of the mean of the fixed matched pairs within one teacher, 5000 resamples. These intervals describe seed variation conditional on the matches.',
        'networks': [{k:v for k,v in case.items() if k not in ('trials','comparison')} for case in cases],
    }
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=filename.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as bundle:
            artwork = _matched_effects_figure(cases)
            if artwork is not None:
                bundle.writestr('paired_effects.png', artwork)
            bundle.writestr('trials.csv', csv_text(trials))
            bundle.writestr('pairs.csv', csv_text(pairs))
            bundle.writestr('summary.csv', csv_text(summaries))
            bundle.writestr('protocol.json', json.dumps(protocol, indent=2))
            bundle.writestr('matched_analysis.json', json.dumps(cases, default=serial))
        tmp.replace(filename)
    finally:
        tmp.unlink(missing_ok=True)
    return filename


def run_saved_matched_suite(blind_pack, private_pack, result_path, trials=192,
                            replica_pack=None, replica_trials=128, split_seed=1743,
                            legacy_topk=8):
    """Run on archived MLPs and fixed target features, with no PyTorch dependency."""
    if trials < 2 or (replica_pack is not None and replica_trials < 2):
        raise ValueError('Provide at least two input SAEs per teacher.')
    bits, clauses, ex, maps, verification = load_saved_dnf_state(blind_pack, private_pack, legacy_topk)
    first = run_matched_dictionary_test('original', bits, clauses, ex, maps,
                                        range(50000, 50000+trials), split_seed)
    first['source'] = verification
    first['target_features'] = 'Saved layer-two POS/NEG SAEs and their original gates.'
    cases = [first]
    if replica_pack is not None:
        for i, (name, bits, clauses, _, ex, maps) in enumerate(matched_replica_teachers(replica_pack, split_seed)):
            start = 60000 + 10000*i
            case = run_matched_dictionary_test(name, bits, clauses, ex, maps,
                                               range(start, start+replica_trials), split_seed)
            case['source'] = Path(replica_pack).name
            case['target_features'] = 'Frozen L2 POS/NEG SAEs fitted once on unlabeled training rows.'
            case['target_seeds'] = [910101+10*i, 910102+10*i]
            cases.append(case)
    return write_matched_results(cases, result_path)

# %% C SIMPLICITY EXPERIMENTS
"""Codelength of an affine map's predictions conditional on fixed features and units."""
from math import comb
import numpy as np

C_BITS = (2, 3, 4, 6, 8, 12, 16, 24)


def _c_nbits(size):
    return (int(size) - 1).bit_length()


def _c_packets(row, rms, intercept):
    """Emit decodable row candidates as (bits, weights, bias, tag), in normalized units."""
    width = len(row)
    header = 2 + 32  # row type and float32 intercept; dimensions are side information
    intercept = float(np.float32(intercept))
    zeros = np.zeros(width)
    yield header, zeros, intercept, 'bias'
    # Parent IDs are a combinatorial rank among the size-s subsets. Sign gets one
    # bit even when a row is all positive, so arbitrary feature orientation is free.
    order = np.argsort(-np.abs(row) * rms, kind='stable')
    distinct = set()
    for count in range(1, width + 1):
        # Include complete ties only; the candidate list is invariant to reordering.
        key = np.abs(row[order]) * rms[order]
        if count < width and np.isclose(key[count-1], key[count], rtol=1e-12, atol=0):
            continue
        idx = np.sort(order[:count])
        vals = row[idx]
        sign = np.sign(vals)
        shared = float(np.float32(np.mean(np.abs(vals))))
        encs = [('tied', shared * sign, 32, 1)]
        largest = float(np.float32(np.max(np.abs(vals))))
        if largest > 0:
            for precision in C_BITS:
                limit = 2**(precision-1)-1
                step = largest / limit
                quant = np.clip(np.rint(vals / step), -limit, limit)
                encs.append((f'q{precision}', step * quant, 32+3, precision))
        encs.append(('raw32', vals.astype(np.float32).astype(float), 0, 32))
        for tag, decoded, overhead, per_weight in encs:
            active = decoded != 0
            s = int(np.sum(active))
            if s == 0:
                continue
            bits = header + _c_nbits(width+1) + _c_nbits(comb(width,s)) + overhead + per_weight*s
            weights = zeros.copy()
            weights[idx[active]] = decoded[active]
            token = (bits, weights.tobytes())
            if token not in distinct:
                distinct.add(token)
                yield bits, weights, intercept, tag


def _c_errors(X, target, vector, intercept, denom):
    return np.sqrt(np.mean((X @ vector + intercept - target)**2, axis=0))/denom


def affine_rate_profile(codes, C, bias, train, validation, test, tolerances=(.01,.05,.10,.20), units=None, safety=.70, finite_domain=False, decision=None, target=None, max_disagreement=0.):
    """Select shortest tested message on validation; evaluate that message on untouched inputs.

    Error is per-row RMSE divided by the training SD of the fixed target row
    (the native C z + b unless an explicit teacher target is supplied).
    Constant rows use a unit error scale. Units may be supplied for named fixed
    feature units; by default use the per-column fit RMS. No test labels tune a code.
    """
    Z, C, b = (np.asarray(x,dtype=np.float64) for x in (codes,C,bias))
    tr, va, te = [np.asarray(x,dtype=int) for x in (train,validation,test)]
    if not 0<=max_disagreement<=1:
        raise ValueError("Decision disagreement must be between zero and one.")
    if not 0<safety<=1:
        raise ValueError("The validation safety factor must lie in (0,1].")
    if min(len(tr),len(va),len(te))==0 or (not finite_domain and len(np.unique(np.r_[tr,va,te]))!=len(tr)+len(va)+len(te)):
        raise ValueError('Supply three nonempty disjoint splits.')
    if finite_domain:
        va=te=np.arange(len(Z))
        safety=1.
    if C.ndim!=2 or Z.ndim!=2 or Z.shape[1]!=C.shape[1] or b.shape!=(len(C),):
        raise ValueError('Map/input dimensions do not match.')
    if not np.isfinite(Z).all() or not np.isfinite(C).all() or not np.isfinite(b).all():
        raise ValueError('Finite codes and coefficients required.')
    if units is None:
        units=np.sqrt(np.mean(Z[tr]**2,axis=0))
        units=np.where(units>0,units,1.)
    units=np.asarray(units,dtype=float)
    if units.shape!=(Z.shape[1],) or np.any(units<=0):
        raise ValueError('Provide a positive unit for each feature.')
    X=Z/units
    C=C*units
    # Center on feature calibration data. The common affine intercept remains in the message.
    center=X[tr].mean(axis=0)
    X=X-center
    b=b+C@center
    native=X@C.T+b
    Y=native if target is None else np.asarray(target,dtype=np.float64)
    if Y.shape!=native.shape or not np.isfinite(Y).all():
        raise ValueError('The fixed target must match the shape of the native readout.')
    def mismatch(a,b):
        different=np.asarray(a)!=np.asarray(b)
        return float(np.mean(np.any(different.reshape(len(different),-1),axis=1)))
    denom=Y[tr].std(axis=0)
    denom=np.where(denom>1e-12,denom,1.)
    rms=np.sqrt((X[tr]**2).mean(axis=0))
    # Enumerate each different joint row message on the common-error Pareto path.
    # At an error breakpoint, each row chooses its shortest feasible packet;
    # equal costs prefer smaller error. This finite candidate library is independent
    # of the requested tolerances, so relaxing fidelity cannot raise the chosen rate.
    # An extra path targeting the native affine map supplies faithful reproductions
    # even when the map already has irreducible deviation from the teacher.
    row_packs = []
    target_error = []
    native_error = []
    for i, row in enumerate(C):
        packs = list(_c_packets(row, rms, b[i]))
        mat = np.stack([p[1] for p in packs])
        prediction = X[va] @ mat.T + np.asarray([p[2] for p in packs])
        row_packs.append(packs)
        for errors, desired in [(target_error, Y), (native_error, native)]:
            errors.append(np.sqrt(np.mean((prediction-desired[va, i, None])**2, axis=0))/denom[i])

    # A proposal contains its exact encoded length, worst row error on validation,
    # weights, offsets and the decoded message type. The two outer bits distinguish
    # rowwise, shared and literal64 descriptions.
    pool = []
    def offer(bits, weights, intercepts, kind):
        values = X[va] @ weights.T + intercepts
        if decision is not None and mismatch(decision(values), decision_truth) > max_disagreement:
            return
        err = np.sqrt(np.mean((values-Y[va])**2, axis=0))/denom
        pool.append((int(bits), float(max(err)), weights, intercepts, kind))
    decision_truth = decision(Y[va]) if decision is not None else None
    visited = set()
    def pareto_rows(row_errors):
        frontiers = []
        for packs, errors in zip(row_packs, row_errors):
            costs = np.asarray([pack[0] for pack in packs], dtype=int)
            order = np.lexsort((np.arange(len(packs)), errors, costs))
            best_error = np.inf
            frontier = []
            for j in order:
                if errors[j] < best_error:
                    frontier.append(j)
                    best_error = errors[j]
            # For ascending thresholds the last admissible entry is cheapest.
            ids = np.asarray(frontier[::-1], dtype=int)
            frontiers.append((errors[ids], ids))
        cutoffs = np.unique(np.concatenate([e for e, _ in frontiers]))
        cutoffs = cutoffs[cutoffs >= max(e[0] for e, _ in frontiers)]
        selected = np.column_stack([ids[np.searchsorted(e,cutoffs,side='right')-1]
                                    for e,ids in frontiers])
        for which in selected:
            key = tuple(which)
            if key in visited:
                continue
            visited.add(key)
            packets = [packs[j] for packs, j in zip(row_packs, which)]
            offer(2+sum(pack[0] for pack in packets), np.stack([pack[1] for pack in packets]),
                  np.array([pack[2] for pack in packets]), 'rowwise')
    pareto_rows(target_error)
    if target is not None:
        pareto_rows(native_error)
    if len(C)>1 and np.any(C):
        direction = np.linalg.svd(C, full_matrices=False)[2][0]
        gains = (C@direction).astype(np.float32).astype(float)
        biases = b.astype(np.float32).astype(float)
        for bits, v, _, tag in _c_packets(direction, rms, 0.):
            offer(2+bits+64*len(C), gains[:,None]*v, biases, 'shared/'+tag)
    offer(2+64*(C.size+len(b)), C, b, 'literal64')

    out=[]
    for eps in tolerances:
        options = [item for item in pool if item[1] <= safety*eps+1e-12]
        if not options:
            out.append(dict(epsilon=eps,bits=None,test_pass=False))
            continue
        bits,max_val,weights,intercepts,kind=min(options,key=lambda x:(x[0],x[1]))
        test_err=_c_errors(X[te],Y[te],weights.T,intercepts,denom)
        tt=(mismatch(decision(X[te]@weights.T+intercepts),decision(Y[te])) if decision is not None else 0.)
        out.append(dict(epsilon=float(eps),bits=int(bits),kind=kind,decision_disagreement=tt,
                        validation_worst=float(max_val),test_worst=float(max(test_err)),
                        test_mean=float(np.mean(test_err)),test_pass=bool(max(test_err)<=eps+1e-12 and tt<=max_disagreement)))
    return out


"""Fidelity-constrained parent counts in frozen DNF hidden layers."""
from itertools import combinations
import numpy as np

ARCHIVE_EXCESS = (0.0025, 0.01, 0.04)  # mean squared error in units of a target's variance
ARCHIVE_ABSOLUTE = (0.05, 0.10, 0.20)
ARCHIVE_FIXED_BUDGETS = (1, 2, 3, 4, 6, 8)


def affine_parent_path(codes, targets, train):
    """Predict all assignments, independently for each target at each parent budget.

    Exhaustive least squares for budgets 0..3 (numerical pseudoinverse);
    afterwards extend the best triple using forward least squares. Dense LS is
    included at the last budget. Column scales and the free bias use train rows.
    """
    raw = np.asarray(codes, dtype=float)
    target = np.asarray(targets, dtype=float)
    train = np.asarray(train)
    source_mean = raw[train].mean(axis=0)
    varying = np.ptp(raw[train], axis=0) > 0
    x = raw[:, varying] - source_mean[varying]
    lengths = np.linalg.norm(x[train], axis=0)
    x /= lengths
    target_mean = target[train].mean(axis=0)
    yc = target[train] - target_mean
    n, width = x.shape
    outputs = target.shape[1]
    predictions = np.broadcast_to(target_mean, (width+1, n, outputs)).copy()
    source = x[train]
    gram = source.T @ source
    cov = source.T @ yc
    chosen = [[] for _ in range(outputs)]
    for k in range(1, min(width, 3)+1):
        candidates = np.array(list(combinations(range(width), k)))
        covs = cov[candidates]
        matrices = gram[candidates[:, :, None], candidates[:, None, :]]
        inverses = np.linalg.pinv(matrices, hermitian=True, rcond=1e-12)
        coefficients = inverses @ covs
        improvement = np.sum(covs * coefficients, axis=1)
        best = np.argmax(improvement, axis=0)
        for out, idx in enumerate(best):
            chosen[out] = list(candidates[idx])
            predictions[k, :, out] += x[:, chosen[out]] @ coefficients[idx, :, out]
    for out in range(outputs):
        support = chosen[out]
        for k in range(4, width+1):
            remaining = np.setdiff1d(np.arange(width), support)
            if len(remaining) == 1:
                new = remaining[0]
            else:
                xs = source[:, support]
                basis, singular, _ = np.linalg.svd(xs, full_matrices=False)
                basis = basis[:, singular > singular[0] * 1e-10]
                residual = yc[:, out] - basis @ (basis.T @ yc[:, out])
                other = source[:, remaining]
                rest = other - basis @ (basis.T @ other)
                variance = np.square(rest).sum(0)
                gain = np.divide(np.square(rest.T @ residual), variance,
                                 out=np.zeros_like(variance), where=variance > 1e-16)
                new = remaining[np.argmax(gain)]
            support.append(new)
            coef = np.linalg.lstsq(source[:, support], yc[:, out], rcond=1e-10)[0]
            predictions[k, :, out] += x[:, support] @ coef
    return predictions


def _archive_rows_for_budget(loss, budget):
    valid = loss <= budget[None, :] + 1e-10
    return np.argmax(valid, axis=0), valid.any(axis=0)


def _trial_sufficiency(codes, ex, maps, model, fit, held_out, seed):
    rng = np.random.default_rng(39217)
    validation, test = np.array_split(rng.permutation(held_out), 2)
    w = maps['w']
    target = np.asarray(ex['h1'],dtype=float) @ w['W2'].T + w['b2']
    original_c2 = codes @ (w['W2'] @ model['P']).T + w['W2'] @ model['d'] + w['b2']
    target_full = np.column_stack((target, original_c2))
    outputs = target.shape[1]
    all_ids = np.arange(len(codes))
    measurements = []
    for split, training, select_id, assess_id in [('cube',all_ids,all_ids,all_ids),('out_of_sample',fit,validation,test)]:
        pp = affine_parent_path(codes, target_full, training)
        for readout, indices in [('W',slice(0,outputs)),('C',slice(outputs,None))]:
            y, preds = target_full[:, indices], pp[:,:,indices]
            spread = np.var(y[training], axis=0)
            good = spread > max(1e-15, spread.max()*1e-12)
            scale = np.where(good, spread, 1.)
            def errors(rows):
                return np.mean((preds[:, rows] - y[rows])**2, axis=1) / scale
            select, eval_error = errors(select_id), errors(assess_id)
            row = {'split':split,'readout':readout,'targets':int(good.sum()),
                   'dense_select':float(select[-1,good].mean()),'dense_eval':float(eval_error[-1,good].mean()),
                   'width':len(preds)-1}
            row['budget_curve']={str(k):float(eval_error[min(k,len(preds)-1),good].mean()) for k in ARCHIVE_FIXED_BUDGETS}
            row['thresholds'] = {}
            for kind, levels in [('excess',ARCHIVE_EXCESS),('absolute',ARCHIVE_ABSOLUTE)]:
                for level in levels:
                    threshold = (select[-1] + level if kind=='excess' else np.full_like(spread,level))
                    chosen, valid = _archive_rows_for_budget(select,threshold)
                    # Dense fallback serves only to evaluate prediction quality when the
                    # requested absolute fidelity is infeasible. Its budget isn't certified.
                    chosen = np.where(valid & good, chosen, np.where(good,len(preds)-1,0))
                    evaluated = eval_error[chosen,np.arange(outputs)]
                    evaluation_threshold = (eval_error[-1]+level if kind=='excess' else np.full_like(spread,level))
                    actual_predictions = preds[chosen,:,np.arange(outputs)].T
                    logits = np.maximum(actual_predictions,0) @ w['W3'].T + w['b3']
                    oracle = np.asarray(ex['logits'])[assess_id].argmax(1)
                    row['thresholds'][kind+'_'+str(level)] = {
                        'mean_k':float(chosen[good].mean()) if valid[good].all() else None,
                        'feasible_rows':int((valid & good).sum()),
                        'eval_mean_error':float(evaluated[good].mean()),
                        'eval_pass_rows':int((good & valid & (evaluated<=evaluation_threshold+1e-10)).sum()),
                        'teacher_accuracy':float(np.mean(logits[assess_id].argmax(1)==oracle)),
                    }
            measurements.append(row)
    return dict(seed=int(seed),profile=measurements)


def run_archived_parent_profiles(cases, reference, network_inputs, workers=1):
    """Analyze saved paired SAE runs. 'reference' supplies the trained SAE routines.

    network_inputs maps case name to (ex, maps). All random SAE seeds and matches
    come from the supplied cases read out of the original matched-results archive.
    """
    result = []
    for case in cases:
        name = case['name']
        fit, hold = np.asarray(case['train_ids']), np.asarray(case['test_ids'])
        ex,maps = network_inputs[name]
        h1 = ex['h1']
        records = []
        def score(trial):
            seed = trial['seed']
            model = reference.train_matched_input_sae(h1[fit], seed)
            z = reference.matched_sae_codes(h1, model, 8).astype(float)
            if int((z>0).any(axis=0).sum()) != trial['live_sources']:
                raise ValueError('Regenerated SAE differs from the saved run.')
            logits = np.maximum((z @ model['P'].T+model['d']) @ maps['w']['W2'].T+maps['w']['b2'],0) @ maps['w']['W3'].T+maps['w']['b3']
            ref_logits = ex['logits']
            logit_nrmse=np.sqrt(np.mean((logits-ref_logits)**2)/np.mean(np.asarray(ref_logits,dtype=float)**2))
            if not np.isclose(logit_nrmse,trial['logit_nrmse'],rtol=1e-5,atol=1e-6):
                raise ValueError('Regenerated SAE logits differ from the saved trial.')
            return _trial_sufficiency(z,ex,maps,model,fit,hold,seed)
        if workers==1:
            records = [score(t) for t in case['trials']]
        else:
            # These NumPy fits are best run as single-BLAS processes.
            # fork inherits the local score closure and read-only dataset.
            import multiprocessing as mp
            if 'fork' not in mp.get_all_start_methods():
                raise ValueError('Use workers=1 on platforms without fork.')
            global _ARCHIVE_SCORE_TRIAL
            _ARCHIVE_SCORE_TRIAL=score
            with mp.get_context('fork').Pool(workers) as pool:
                records = pool.map(_archive_parallel_trial,case['trials'],chunksize=2)
        result.append(dict(name=name,trials=records))
    return result


def _archive_parallel_trial(trial):
    return _ARCHIVE_SCORE_TRIAL(trial)


def summarize_archived_profiles(studies, matched_cases):
    """Summarize using the original, disjoint firing/fidelity matched pairs."""
    output=[]
    for group, case in zip(studies,matched_cases,strict=True):
        if group['name'] != case['name']:
            raise ValueError('Networks must be in the same order.')
        by_seed={t['seed']:{(r['split'],r['readout']):r for r in t['profile']}
                 for t in group['trials']}
        pairs=case['comparison']['primary']['pairs']
        for split in ['cube','out_of_sample']:
            for readout in ['W','C']:
                table={s:d[split,readout] for s,d in by_seed.items()}
                exemplar=next(iter(table.values()))
                for threshold in exemplar['thresholds']:
                    def row(s):
                        return table[s]['thresholds'][threshold]
                    valid=[p for p in pairs if row(p['high_seed'])['mean_k'] is not None
                           and row(p['low_seed'])['mean_k'] is not None]
                    if not valid:
                        output.append({'network':case['name'],'split':split,'readout':readout,
                                       'criterion':threshold,'all_matched_pairs':len(pairs),
                                       'n_pairs':0})
                        continue
                    hi=np.array([row(p['high_seed'])['mean_k'] for p in valid])
                    lo=np.array([row(p['low_seed'])['mean_k'] for p in valid])
                    d=hi-lo
                    rng=np.random.default_rng(1271)
                    indices=rng.integers(len(valid),size=(5000,len(valid)))
                    ci=np.quantile(d[indices].mean(axis=1),[.025,.975]).tolist()
                    result={'network':case['name'],'split':split,'readout':readout,
                            'criterion':threshold,'all_matched_pairs':len(pairs),
                            'n_pairs':len(valid),'low_k':float(lo.mean()),'high_k':float(hi.mean()),
                            'difference':float(d.mean()),'bootstrap_ci':ci,
                            'fewer':int((d<0).sum()),'more':int((d>0).sum()),'same':int((d==0).sum()),
                            'row_coverage':float(np.mean([row(p[key])['eval_pass_rows']/table[p[key]]['targets']
                                    for p in valid for key in ['low_seed','high_seed']])),
                            'full_accuracy':float(np.mean([row(p[key])['teacher_accuracy'] for p in valid
                                                          for key in ['low_seed','high_seed']])),
                            'full_relative_mse':float(np.mean([table[p[key]]['dense_eval'] for p in valid
                                                              for key in ['low_seed','high_seed']]))}
                    output.append(result)
    return output


"""Two-clause transfer probes on the archived dictionaries.

Primary predeclared outcome: test normalized squared error with two input parents
for held-out affine sums/differences of distinct true clauses. The comparison
banks preserve all literals and the disjoint width-two structure and jointly
rewire clauses, ensuring that no original clause appears in a comparison bank.
"""
from itertools import combinations
import numpy as np


def _perfect_pairings(items):
    if not items:
        yield ()
        return
    first=items[0]
    for i in range(1,len(items)):
        for rest in _perfect_pairings(items[1:i]+items[i+1:]):
            yield ((first,items[i]),)+rest


def make_transfer_bank(bits,clauses,seed=25431,*,clause_gate="and"):
    if clause_gate not in ("and","or"):
        raise ValueError("Select and/or for the primitive clause type.")
    if not clauses or any(len(term)!=2 for term in clauses):
        raise ValueError('Expected disjoint width-two clauses.')
    literals=sorted(s for term in clauses for s in term)
    if len(set(literals))!=len(literals):
        raise ValueError('Transfer null requires disjoint literals.')
    original={frozenset(c) for c in clauses}
    alternatives=[p for p in _perfect_pairings(literals)
                  if all(frozenset(c) not in original for c in p)]
    order=np.random.default_rng(seed).permutation(len(alternatives))
    banks=[clauses]+[alternatives[i] for i in order[:4]]
    outputs=[];schema=[]
    for idx,terms in enumerate(banks):
        indicator=[]
        for term in terms:
            values=np.full(len(bits),clause_gate=="and",dtype=bool)
            for lit in term:
                column=bits[:,int(lit.removeprefix('~')[1:])].astype(bool)
                literal = ~column if lit.startswith('~') else column
                values = (values & literal) if clause_gate=='and' else (values | literal)
            indicator.append(values.astype(float))
        for a,b in combinations(indicator,2):
            for op,delta in [('sum',a+b),('diff',a-b),('and',a*b),('or',np.maximum(a,b)),('xor',a+b-2*a*b)]:
                outputs.append(delta); schema.append((idx,op))
    return np.column_stack(outputs),schema


def _short_readouts(z,y,fit,assess):
    """Exhaustive enumeration of 1-, 2-, 3-parent affine least squares."""
    x=np.asarray(z,dtype=float); allow=np.ptp(x[fit],axis=0)>0
    x=x[:,allow];x=x-x[fit].mean(0)
    x/=np.linalg.norm(x[fit],axis=0)
    mx=y[fit].mean(axis=0); design=x[fit]; res=y[fit]-mx
    gram=design.T@design; cov=design.T@res
    ntest=len(assess); dim=x.shape[1]; nout=y.shape[1]
    out=[]
    for k in (1,2,3):
        if dim < k:
            out.append(out[-1] if out else np.tile(mx,(ntest,1)))
            continue
        combos=np.array(list(combinations(range(dim),k)))
        grams=gram[combos[:,:,None],combos[:,None,:]]
        rhs=cov[combos]
        coef=np.linalg.pinv(grams,hermitian=True,rcond=1e-12)@rhs
        best=np.argmax(np.sum(rhs*coef,axis=1),axis=0)
        weights=coef[best,:,np.arange(nout)]
        out.append(np.einsum('tji,ji->tj',x[assess][:,combos[best]],weights)+mx)
    return np.asarray(out)


def archive_transfer_trial(z,labels,schema,fit_ids,seed):
    # All downstream fitting and scoring uses 128 assignments disjoint from the
    # 128 on which the original matched experiment scored final clause recovery.
    fit,test=np.array_split(np.random.default_rng(83419).permutation(fit_ids),2)
    pred=_short_readouts(z,labels,fit,test)
    errors=((pred-labels[test])**2).mean(axis=1)/np.var(labels,axis=0)
    records=[]
    for family,operations in [('affine',('sum','diff')),('boolean',('and','or','xor'))]:
        for bank in ['true','rewired']:
            keep=np.array([((i==0)==(bank=='true')) and op in operations for i,op in schema])
            means=errors[:,keep].mean(1)
            records.append(dict(family=family,bank=bank,error=means.tolist(),probes=int(sum(keep))))
    return dict(seed=seed,records=records)


"""Reproduce private fixed-network tests using the original, disjoint SAE matches."""
from collections import defaultdict
from pathlib import Path
import json
import zipfile
import numpy as np


def score_fixed_code_trial(codes, teacher, weights, model, fit, held_out, rate_profile, seed, teacher_u2=None):
    """Code the actual fitted W2 P and affine offset. No replacement coefficient fit."""
    c = weights['W2'] @ model['P']
    b = weights['W2'] @ model['d'] + weights['b2']
    def decision(hidden):
        return (np.maximum(hidden,0) @ weights['W3'].T+weights['b3']).argmax(axis=1)
    native = np.asarray(codes,dtype=float)@c.T+b
    native_logits = np.maximum(native,0) @ weights['W3'].T+weights['b3']
    teacher = np.asarray(teacher,dtype=float)
    native_errors = int(np.sum(decision(native)!=teacher.argmax(1)))
    rate = rate_profile(codes,c,b,fit,held_out,held_out,tolerances=(.025,.05,.1,.2),
                        finite_domain=True,decision=decision)
    extra = {}
    if teacher_u2 is not None:
        target = np.asarray(teacher_u2,dtype=float)
        np.testing.assert_array_equal(decision(target),teacher.argmax(1))
        scale = target[fit].std(0)
        scale = np.where(scale>1e-12,scale,1.)
        worst = float(np.max(np.sqrt(np.mean((target-native)**2,axis=0))/scale))
        extra = dict(dense_worst_nrmse=worst, assignments=len(target),
                     w_rate=rate_profile(codes,c,b,fit,held_out,held_out,tolerances=(.3,.5),
                                         finite_domain=True,decision=decision,target=target,max_disagreement=.02),
                     w_rate_strict=rate_profile(codes,c,b,fit,held_out,held_out,tolerances=(.3,.5),
                                                finite_domain=True,decision=decision,target=target,max_disagreement=0.))
    return dict(seed=int(seed),native_teacher_mismatches=native_errors,
                native_teacher_logit_nrmse=float(np.sqrt(np.sum((native_logits-teacher)**2)/np.sum(teacher**2))),
                literal_rate=rate,**extra)


def archived_simplicity_suite(blind_pack, private_pack, replica_pack, matched_results,
                              reference, rate_profile=None, modes=('parents','rate','transfer'), workers=1):
    """Use the existing MLP weights, fit seeds, truth tables and fixed disjoint seed pairs.

    'reference' supplies the original DNF project functions. 'rate_profile' is the
    affine_rate_profile implementation. Specify workers=1 on platforms without fork.
    """
    with zipfile.ZipFile(matched_results) as data:
        cases=json.loads(data.read('matched_analysis.json'))
    bits,clauses,ex,maps,_=reference.load_saved_dnf_state(blind_pack,private_pack,8)
    inputs={'original':(bits,clauses,ex,maps)}
    for name,b,c,_,e,m in reference.matched_replica_teachers(replica_pack,1743):
        inputs[name]=(b,c,e,m)
    result=[]
    for case in cases:
        name=case['name']
        bits,clauses,ex,maps=inputs[name]
        fit=np.asarray(case['train_ids']);test=np.asarray(case['test_ids'])
        pairs=case['comparison']['primary']['pairs']
        paired_seeds={p[k] for p in pairs for k in ('high_seed','low_seed')}
        if 'transfer' in modes:
            labels,schema=make_transfer_bank(bits,clauses)
        source=ex['h1']
        def one(trial):
            seed=trial['seed']
            model=reference.train_matched_input_sae(source[fit],seed)
            codes=reference.matched_sae_codes(source,model,8).astype(float)
            out={'seed':seed}
            if 'parents' in modes:
                out.update(_trial_sufficiency(codes,ex,maps,model,fit,test,seed))
            if seed in paired_seeds:
                if 'rate' in modes:
                    rate=score_fixed_code_trial(codes,ex['logits'],maps['w'],model,fit,test,rate_profile,seed,
                                                teacher_u2=source@maps['w']['W2'].T+maps['w']['b2'])
                    if rate['native_teacher_mismatches']!=trial['teacher_errors'] or not np.isclose(
                            rate['native_teacher_logit_nrmse'],trial['logit_nrmse'],atol=1e-6,rtol=1e-5):
                        raise ValueError('Regenerated candidate differs from the saved teacher fidelity.')
                    out.update(rate)
                if 'transfer' in modes:
                    out.update(archive_transfer_trial(codes,labels,schema,fit,seed))
            return out
        all_trials=case['trials'] if 'parents' in modes else [t for t in case['trials'] if t['seed'] in paired_seeds]
        if workers<=1: records=[one(t) for t in all_trials]
        else:
            import multiprocessing as mp
            if 'fork' not in mp.get_all_start_methods():
                raise ValueError('Use workers=1 on platforms without fork.')
            global _ARCHIVE_SCORE_TRIAL
            _ARCHIVE_SCORE_TRIAL=one
            with mp.get_context('fork').Pool(workers) as pool:
                records=pool.map(_archive_worker_entry,all_trials,chunksize=1)
        result.append(dict(name=name,trials=records))
    return result


def _archive_worker_entry(trial):
    return _ARCHIVE_SCORE_TRIAL(trial)


def summarize_fixed_code_rate(results,cases):
    summary=[]
    for result,case in zip(results,cases,strict=True):
        by_id={r['seed']:r for r in result['trials'] if 'literal_rate' in r}
        epsilons=[r['epsilon'] for r in next(iter(by_id.values()))['literal_rate']]
        for i,eps in enumerate(epsilons):
            pairs=case['comparison']['primary']['pairs']
            hi=[];lo=[]; werr=[]
            for pair in pairs:
                h,l=(by_id[pair[s]] for s in ('high_seed','low_seed'))
                if h['native_teacher_mismatches']!=l['native_teacher_mismatches']:
                    raise ValueError('Pair has different teacher error counts.')
                uh,ul=h['literal_rate'][i],l['literal_rate'][i]
                if not (uh['test_pass'] and ul['test_pass']):
                    continue
                if uh['decision_disagreement']!=0 or ul['decision_disagreement']!=0:
                    raise ValueError('A compressed map altered reference decisions.')
                hi.append(uh['bits']);lo.append(ul['bits']);werr.append(h['native_teacher_mismatches'])
            hi=np.asarray(hi);lo=np.asarray(lo);delta=hi-lo
            entry=dict(network=case['name'],epsilon=eps,requested_pairs=len(pairs),passed_pairs=len(hi))
            if len(hi):
                ii=np.random.default_rng(1271).integers(len(hi),size=(5000,len(hi)))
                entry.update(high_bits=float(hi.mean()),low_bits=float(lo.mean()),delta_bits=float(delta.mean()),
                    bootstrap_ci=np.quantile(delta[ii].mean(axis=1),[.025,.975]).tolist(),
                    fewer=int(sum(delta<0)),more=int(sum(delta>0)),ties=int(sum(delta==0)),
                    mean_teacher_mismatches=float(np.mean(werr)))
            summary.append(entry)
    return summary



def summarize_teacher_code_rate(results,cases,max_disagreement=.02):
    """Summarize the previous matched pairs passing the common W error and decision constraints."""
    if max_disagreement not in (0., .02):
        raise ValueError('Saved W-relative profiles cover zero and 2% disagreement.')
    rate_key = 'w_rate_strict' if max_disagreement == 0. else 'w_rate'
    out=[]
    for result,case in zip(results,cases,strict=True):
        by_id={r['seed']:r for r in result['trials'] if rate_key in r}
        pairs=case['comparison']['primary']['pairs']
        for i,eps in enumerate((.3,.5)):
            matched=[(by_id[p['high_seed']],by_id[p['low_seed']]) for p in pairs]
            feasible=[(h,l) for h,l in matched if h[rate_key][i]['test_pass'] and l[rate_key][i]['test_pass']]
            entry=dict(network=case['name'],epsilon=eps,max_disagreement=max_disagreement,
                       requested_pairs=len(pairs),passed_pairs=len(feasible),
                       dense_worst_nrmse_median=float(np.median([r['dense_worst_nrmse'] for r in by_id.values()])),
                       dense_worst_nrmse_max=float(max(r['dense_worst_nrmse'] for r in by_id.values())),
                       dense_fidelity_eligible_pairs=sum(all(r['dense_worst_nrmse']<=eps and
                                                r['native_teacher_mismatches']/r['assignments']<=max_disagreement for r in pair)
                                                for pair in matched))
            if feasible:
                hi=np.array([h[rate_key][i]['bits'] for h,l in feasible])
                lo=np.array([l[rate_key][i]['bits'] for h,l in feasible])
                if any(row[rate_key][i]['decision_disagreement'] > max_disagreement for pair in feasible for row in pair):
                    raise AssertionError('Passing trial violates its decision fidelity.')
                d=hi-lo; ids=np.random.default_rng(1271).integers(len(d),size=(5000,len(d)))
                modes=[r[rate_key][i]['kind'] for p in feasible for r in p]
                entry.update(high_bits_mean=float(hi.mean()),low_bits_mean=float(lo.mean()),
                    delta_mean=float(d.mean()),high_bits_median=float(np.median(hi)),
                    low_bits_median=float(np.median(lo)),delta_median=float(np.median(d)),
                    bootstrap_ci=np.quantile(d[ids].mean(axis=1),[.025,.975]).tolist(),
                    literal_fraction=float(np.mean([m=='literal64' for m in modes])),
                    max_worst_nrmse=max(r[rate_key][i]['test_worst'] for p in feasible for r in p),
                    max_decision_disagreement=max(r[rate_key][i]['decision_disagreement'] for p in feasible for r in p))
            out.append(entry)
    return out


"""Optional exhaustive validation of the empirical affine parent-count profile."""
_EXACT_SWEEP_SOURCE = r'''
/* Enumerate affine-regression supports by sequentially projecting conditional
   covariance matrices. Columns and targets are standardized beforehand.
   Workspace storage is O(K^3 + K^2 M); no model weights are updated. */
#include <algorithm>
#include <cmath>
#include <vector>
extern "C" int exact_parent_sweep(int width, int outputs, const double* gram,
                                  const double* cov, double* best) {
    if (width > 25 || width < 1 || outputs < 1) return -1;
    const int gg=width*width,hh=width*outputs;
    std::vector<double> g((width+1)*gg),h((width+1)*hh),energy((width+1)*outputs);
    std::copy(gram,gram+gg,g.begin());
    std::copy(cov,cov+hh,h.begin());
    std::fill(best,best+(width+1)*outputs,0.);
    auto visit=[&](auto&& visit,int start,int k)->void{
        const double* gp=&g[k*gg]; const double* hp=&h[k*hh];
        const double* ep=&energy[k*outputs];
        for(int j=start;j<width;++j){
            const double v=gp[j*width+j];
            // A linearly redundant parent cannot improve any descendant over
            // the same support with that parent omitted.
            if (v<1e-12) continue;
            const double inv=1./v;
            double* en=&energy[(k+1)*outputs];
            const double* hj=&hp[j*outputs];
            double* bk=&best[(k+1)*outputs];
            for(int q=0;q<outputs;++q){
                en[q]=ep[q]+hj[q]*hj[q]*inv;
                bk[q]=std::max(bk[q],en[q]);
            }
            if(j+1==width) continue;
            double* ng=&g[(k+1)*gg];
            double* nh=&h[(k+1)*hh];
            for(int a=j+1;a<width;++a){
                const double f=gp[j*width+a]*inv;
                for(int c=a;c<width;++c)
                    ng[a*width+c]=gp[a*width+c]-f*gp[j*width+c];
                for(int q=0;q<outputs;++q)
                    nh[a*outputs+q]=hp[a*outputs+q]-f*hj[q];
            }
            visit(visit,j+1,k+1);
        }
    };
    visit(visit,0,0);
    // The score uses at most k parents, so columns with rank deficit and
    // genuinely constant targets still have valid entries.
    for(int k=1;k<=width;++k)
        for(int q=0;q<outputs;++q)
            best[k*outputs+q]=std::max(best[k*outputs+q],best[(k-1)*outputs+q]);
    return 0;
}
'''


def _exact_parent_losses(codes, targets, engine):
    """Minimum in-sample MSE / target variance for each row and each support size."""
    import numpy as np
    x, y = np.asarray(codes,dtype=float), np.asarray(targets,dtype=float)
    if x.ndim != 2 or y.ndim != 2 or len(x) == 0 or len(x) != len(y):
        raise ValueError('Supply aligned, nonempty code and target matrices.')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Exact regression requires finite inputs.')
    x = x[:,np.ptp(x,axis=0)>0]
    x -= x.mean(0)
    x /= np.linalg.norm(x,axis=0)
    centered = y-y.mean(0)
    lengths = np.linalg.norm(centered,axis=0)
    standardized = centered/np.where(lengths>0,lengths,1.)
    width, outputs = x.shape[1], y.shape[1]
    if not width:
        return np.where(lengths>0, 1., 0.)[None,:]
    if width > 25:
        raise ValueError('Exact subset enumeration supports at most 25 varying feature columns.')
    explained = np.zeros((width+1,outputs))
    rc = engine.exact_parent_sweep(width,outputs,x.T@x,x.T@standardized,explained)
    if rc:
        raise RuntimeError('Native subset enumeration failed.')
    return np.where(lengths>0, np.maximum(1-explained,0), 0.)


def _check_exact_engine(engine):
    """Compare every budget against independent least-squares fits, including collinearity."""
    from itertools import combinations
    import numpy as np
    rng = np.random.default_rng(7948)
    for i in range(5):
        x = rng.normal(size=(32,8))
        y = rng.normal(size=(32,4))
        if i==4:
            x[:,7] = x[:,3]
        direct = []
        for k in range(9):
            losses = []
            for ids in combinations(range(8),k):
                design = np.column_stack((np.ones(32),x[:,ids]))
                residual = design@np.linalg.lstsq(design,y,rcond=None)[0]-y
                losses.append(np.mean(residual**2,axis=0)/y.var(0))
            direct.append(np.min(losses,axis=0))
        np.testing.assert_allclose(_exact_parent_losses(x,y,engine),direct,atol=2e-10)


def _exact_parent_worker(seed):
    return _EXACT_PARENT_JOB(seed)


def _exact_parent_study_from_states(cases, states, reference, workers):
    import ctypes
    import json
    import multiprocessing as mp
    from pathlib import Path
    import shutil
    import subprocess
    import sys
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    import zipfile
    import numpy as np

    if workers < 1:
        raise ValueError('workers must be positive.')
    if workers > 1 and 'fork' not in mp.get_all_start_methods():
        raise ValueError('Select workers=1 on systems without fork.')
    compiler = shutil.which('c++') or shutil.which('g++') or shutil.which('clang++')
    if compiler is None:
        raise RuntimeError('The exact DNF suite requires a C++17 compiler.')
    results=[]
    with TemporaryDirectory(prefix='dnf_exact_subset_') as folder:
        source = Path(folder)/'subset_sweep.cpp'
        source.write_text(_EXACT_SWEEP_SOURCE)
        compiled = Path(folder)/'subset_sweep.so'
        libflag = '-dynamiclib' if sys.platform=='darwin' else '-shared'
        subprocess.run([compiler,'-O3','-std=c++17',libflag,'-fPIC',str(source),'-o',str(compiled)],
                       check=True,capture_output=False)
        engine = ctypes.CDLL(str(compiled))
        ptr = np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
        engine.exact_parent_sweep.argtypes = [ctypes.c_int,ctypes.c_int,ptr,ptr,ptr]
        _check_exact_engine(engine)
        for case in cases:
            ex,maps = states[case['name']]
            h1, weights = ex['h1'], maps['w']
            fit = np.array(case['train_ids'])
            pairs = case['comparison']['primary']['pairs']
            seeds = [p[k] for p in pairs for k in ('high_seed','low_seed')]
            width = weights['W2'].shape[0]
            teacher = h1@weights['W2'].T+weights['b2']
            def score(seed):
                params = reference.train_matched_input_sae(h1[fit],seed)
                z = reference.matched_sae_codes(h1.astype(np.float32,copy=False),params,8)
                c = weights['W2']@params['P']
                b = weights['W2']@params['d']+weights['b2']
                native = np.asarray(z,dtype=float)@c.T+b
                curve = _exact_parent_losses(z,np.column_stack((teacher,native)),engine)
                item = {'seed':seed}
                for name,loss in [('W',curve[:,:width]),('C',curve[:,width:])]:
                    item[name]={}
                    for rule,limit in [('relative',loss[-1]+.01),('absolute_0.01',.01),('absolute_0.1',.1)]:
                        good=loss<=limit+1e-10
                        item[name][rule]=float(good.argmax(0).mean()) if good.any(0).all() else None
                return item
            if workers==1:
                records=[score(s) for s in seeds]
            else:
                global _EXACT_PARENT_JOB
                _EXACT_PARENT_JOB=score
                try:
                    with mp.get_context('fork').Pool(workers) as pool:
                        records=pool.map(_exact_parent_worker,seeds)
                finally:
                    _EXACT_PARENT_JOB=None
            by_id={r['seed']:r for r in records}
            summaries=[]
            for target in ['C','W']:
                for rule in ['relative','absolute_0.1']:
                    paired=[(by_id[p['high_seed']][target][rule],by_id[p['low_seed']][target][rule]) for p in pairs]
                    eligible=[v for v in paired if all(value is not None for value in v)]
                    summary=dict(target=target,rule=rule,pairs=len(eligible))
                    if eligible:
                        levels=np.asarray(eligible);d=levels[:,0]-levels[:,1]
                        samples=np.random.default_rng(1271).integers(len(d),size=(5000,len(d)))
                        summary.update(low=float(levels[:,1].mean()),high=float(levels[:,0].mean()),
                                       diff=float(d.mean()),CI=np.quantile(d[samples].mean(1),[.025,.975]).tolist())
                    summaries.append(summary)
            results.append(dict(name=case['name'],trials=records,summaries=summaries))
    return results


def _exact_reference(reference):
    if reference is not None:
        return reference
    from types import SimpleNamespace
    return SimpleNamespace(train_matched_input_sae=train_matched_input_sae,
                           matched_sae_codes=matched_sae_codes,
                           load_saved_dnf_state=load_saved_dnf_state,
                           matched_replica_teachers=matched_replica_teachers)


def run_exact_parent_study(blind_pack, private_pack, replica_pack, matched_results,
                           reference=None, workers=1):
    """Exhaustively score affine parent budgets for every matched SAE on the Boolean cube.

    Compiles the embedded numerical kernel in a temporary directory. Requires a
    C++17 compiler on Linux or macOS. Uses only the matched pairs from the original
    SAE study. A freely fitted bias costs no parent. Per-neuron distortion is
    measured in units of that target's variance on the entire truth table.
    """
    import json
    import zipfile
    reference = _exact_reference(reference)
    with zipfile.ZipFile(matched_results) as z:
        cases = json.loads(z.read('matched_analysis.json'))
    _,_,ex,maps,_ = reference.load_saved_dnf_state(blind_pack,private_pack,8)
    states = {'original': (ex,maps)}
    for name,_,_,_,ex,maps in reference.matched_replica_teachers(replica_pack,1743):
        states[name]=(ex,maps)

    return _exact_parent_study_from_states(cases, states, reference, workers)


def run_exact_cnf_study(cases, reference=None, workers=1):
    """Apply the same exhaustive parent-set search to the original CNF study pairs."""
    import numpy as np
    reference = _exact_reference(reference)
    states = {}
    for case in cases:
        w = {k: np.asarray(v,dtype=float) for k,v in case['weights'].items()}
        n = w['W1'].shape[1]
        bits = ((np.arange(1<<n)[:,None] >> np.arange(n)) & 1).astype(float)
        h1 = np.maximum((1.5*bits)@w['W1'].T+w['b1'],0.)
        states[case['name']] = ({'h1':h1}, {'w':w})
    return _exact_parent_study_from_states(cases, states, reference, workers)


"""Controlled, full-cube tests of readout simplicity in equivalent feature bases."""
from itertools import combinations
from functools import lru_cache
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linear_sum_assignment

_BOOLEAN_TOL = (1e-9, .05, .10, .20)


def _bc_rotation(width, rng):
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    return q * np.where(np.diag(r) < 0, -1., 1.)


def _bc_clause_inputs(family, rng):
    bits = (np.arange(256)[:, None] >> np.arange(8)) & 1
    while True:
        terms, cols = [], []
        for j in range(8):
            idx = np.sort(rng.choice(8, size=2 + (j % 3 == 0), replace=False))
            # Both signs are allowed, and latent atoms may share raw literals.
            sign = rng.integers(0, 2, len(idx))
            literals = bits[:, idx] == sign[None, :]
            if family == 'CNF':
                col = literals.any(axis=1)
            elif family == 'parity_vote':
                col = (literals.sum(axis=1) % 2) > 0
            else:
                col = literals.all(axis=1)
            cols.append(col.astype(float))
            terms.append([(int(i), int(s)) for i, s in zip(idx, sign)])
        atoms = np.column_stack(cols)
        if np.linalg.matrix_rank(atoms-atoms.mean(axis=0)) == 8:
            return bits, atoms, terms


def _bc_targets(family, atoms, rng):
    while True:
        widths = np.array([1, 2, 3, 4, 6, 8])
        w = np.zeros((len(widths), atoms.shape[1]))
        for row, count in zip(w, widths):
            row[rng.choice(atoms.shape[1], size=count, replace=False)] = 1.
        if family == 'dense_null':
            w = rng.normal(size=w.shape)
            bias = -np.median(atoms @ w.T, axis=0)
        elif family == 'CNF':
            bias = .5 - widths
        elif family == 'parity_vote':
            bias = -.5 - (widths // 2)
        else:
            bias = np.full(len(widths), -.5)
        y = atoms @ w.T + bias
        if np.linalg.matrix_rank(w) == len(w):
            return w, bias, y


def _bc_unsupervised_basis(sensor, train_rows, rng):
    """PCA and symmetric FastICA fitted to unlabeled, mixed hidden states."""
    x = sensor[train_rows] - sensor[train_rows].mean(0)
    eig, v = np.linalg.eigh(x.T @ x / len(x))
    pca = v[:, ::-1]
    whitening = v / np.sqrt(eig)
    white = x @ whitening
    visiting = _bc_rotation(white.shape[1], rng)
    for step in range(1, 501):
        g = np.tanh(white @ visiting)
        proposal = white.T @ g / len(x) - visiting * np.mean(1. - g*g, axis=0)
        u, _, vt = np.linalg.svd(proposal, full_matrices=False)
        new = u @ vt
        converged = np.max(1 - np.abs(np.sum(new*visiting, axis=0))) < 1e-6
        visiting = new
        if converged:
            break
    return pca, whitening @ visiting, step, bool(converged)


def _bc_alignment(code, atoms, fit, test):
    def norm_col(x):
        z = x - x.mean(0)
        norm = np.linalg.norm(z, axis=0)
        return np.divide(z, norm, out=np.zeros_like(z), where=norm > 0)
    train_corr = norm_col(code[fit]).T @ norm_col(atoms[fit])
    eval_corr = norm_col(code[test]).T @ norm_col(atoms[test])
    i, j = linear_sum_assignment(-np.abs(train_corr))
    return float(np.clip(np.mean(eval_corr[i, j] * np.sign(train_corr[i, j])), -1., 1.))


@lru_cache(maxsize=12)
def _bc_supports(width):
    return [(k, s) for k in range(width+1) for s in combinations(range(width), k)]


def _bc_budget_fit(x, y, fit, valid, test):
    """Exact enumeration. Also validate a training-fitted choice of support on unseen inputs."""
    sizes = _bc_supports(x.shape[1])
    fullxc, fullyc = x-x.mean(0), y-y.mean(0)
    xc, yc = x-x[fit].mean(0), y-y[fit].mean(0)
    holdout = np.r_[valid, test]
    nfull = np.linalg.norm(fullyc, axis=0)
    nvalid = np.linalg.norm(y[valid] - y[valid].mean(0), axis=0)
    ntest = np.linalg.norm(y[test] - y[test].mean(0), axis=0)
    if min(nfull.min(), nvalid.min(), ntest.min()) < 1e-12:
        raise ValueError('Expected nonconstant real targets in each scoring partition')
    full_gram, full_xy = fullxc.T @ fullxc, fullxc.T @ fullyc
    train_gram, train_xy = xc[fit].T @ xc[fit], xc[fit].T @ yc[fit]
    errs, val_errs, test_errs = [], [], []
    for k, cols in sizes:
        ids = np.asarray(cols, dtype=int)
        if k:
            # All designs in this suite have full column rank on the training partition.
            ix = np.ix_(ids, ids)
            a = np.linalg.solve(full_gram[ix], full_xy[ids])
            b = np.linalg.solve(train_gram[ix], train_xy[ids])
            full_res = fullxc[:, ids] @ a - fullyc
            withheld = xc[holdout][:, ids] @ b - yc[holdout]
        else:
            full_res, withheld = fullyc, yc[holdout]
        errs.append(np.linalg.norm(full_res, axis=0) / nfull)
        val_errs.append(np.linalg.norm(withheld[:len(valid)], axis=0) / nvalid)
        test_errs.append(np.linalg.norm(withheld[len(valid):], axis=0) / ntest)
    widths = np.array([n for n, _ in sizes])
    full_scores, val_scores, out_scores = map(np.asarray, (errs, val_errs, test_errs))
    budget = np.arange(x.shape[1]+1)
    rows = np.arange(y.shape[1])
    full = np.stack([full_scores[widths == k].min(axis=0) for k in budget])
    # For each k prefer the fit whose validation error is lowest. Then choose k using validation.
    valid_best = np.stack([np.where(widths[:,None] == k, val_scores, np.inf).argmin(axis=0) for k in budget])
    valid_curve = val_scores[valid_best, rows[None, :]]
    output = {}
    for tol in _BOOLEAN_TOL:
        if not (np.all(full[-1] <= tol) and np.all(valid_curve[-1] <= tol)):
            raise ArithmeticError('Full equivalent affine map is not feasible')
        optimal = np.argmax(full <= tol, axis=0)
        select = np.argmax(valid_curve <= tol, axis=0)
        selected_ids = valid_best[select, rows]
        label = 'exact' if tol < 1e-8 else f'{tol:.2f}'
        output[label] = dict(full_min_parents=optimal.tolist(), full_mean=float(optimal.mean()),
                             validation_selected_parents=select.tolist(),
                             heldout_nrmse=out_scores[selected_ids, rows].tolist())
    return output


def _bc_eval_variant(name, basis, atoms, weights, bias, targets, train, valid, test):
    codes = atoms @ basis
    readout = np.linalg.solve(basis, weights.T).T
    drift = float(np.max(np.abs(codes @ readout.T + bias - targets)))
    assert drift < 1e-9
    scale = np.std(codes, axis=0)
    mass = (readout * scale)**2
    p = mass/mass.sum(1,keepdims=True)
    entropy = -np.sum(p * np.log(np.where(p>0,p,1)), axis=1)
    wire = (np.abs(readout) > 1e-10*np.max(np.abs(readout),axis=1,keepdims=True)).sum(1)
    out = dict(basis=name, semantic_score=_bc_alignment(codes, atoms, train, test),
               direct_support=float(wire.mean()), effective_parents=float(np.exp(entropy).mean()),
               max_abs_drift=drift, rank=int(np.linalg.matrix_rank(readout)),
               budget=_bc_budget_fit(codes,targets,train,valid,test))
    assert np.array_equal(wire,out['budget']['exact']['full_min_parents'])
    return out


def iter_boolean_simplicity_cases(seed=17313, formula_seeds=12):
    """Yield one exact frozen multi-output teacher per DNF/CNF/parity/null problem.

    Each case includes (atoms, targets, weights, bias, train, valid, test).
    Each (name, basis) has codes=atoms @ basis, C=solve(basis,weights.T).T,
    targets=codes @ C.T + bias. Rows are assignments, columns are features.
    """
    tasks=('DNF','CNF','parity_vote','dense_null')
    for f, family in enumerate(tasks):
        for repeat in range(formula_seeds):
            rng=np.random.default_rng(seed+3001*f+37*repeat)
            # Redraw a problem only if a target is constant-sign on the cube or the
            # input design loses rank on the fit partition.
            for _ in range(1000):
                bits, atoms, terms=_bc_clause_inputs(family,rng)
                w,b,y=_bc_targets(family,atoms,rng)
                train,valid,test=np.split(rng.permutation(len(bits)),[128,192])
                varying=[np.all(np.std(y[idx],axis=0)>1e-10) for idx in (valid,test)]
                if (np.linalg.matrix_rank(atoms[train]-atoms[train].mean(0))==atoms.shape[1]
                    and np.all(np.ptp((y>0).astype(int),axis=0)>0) and all(varying)):
                    break
            else:
                raise RuntimeError('No nondegenerate gate family found')
            sensor_basis=_bc_rotation(8,rng)
            sensor=atoms@sensor_basis
            pca,ica,iters,converged=_bc_unsupervised_basis(sensor,train,rng)
            signed=np.eye(8)[:,rng.permutation(8)]*rng.choice((-1.,1.),size=8)
            bases=[('semantic',np.eye(8)),('relabel',signed),('sensor',sensor_basis),
                   ('pca',sensor_basis@pca),('ica',sensor_basis@ica)]
            # Deliberately target-derived. This remains a full-rank transform since W has 6 independent rows.
            axes=w.T/np.linalg.norm(w,axis=1)
            bases.append(('readout_leak',np.column_stack((axes,null_space(w)))))
            if family=='DNF':
                for j in range(len(w)):
                    assert np.array_equal(y[:,j]>0,np.any(atoms[:,w[j]>0]>0,axis=1))
            if family=='CNF':
                for j in range(len(w)):
                    assert np.array_equal(y[:,j]>0,np.all(atoms[:,w[j]>0]>0,axis=1))
            yield dict(task=family, repeat=repeat, bits=bits, atoms=atoms,
                       terms=terms, weights=w, bias=b, targets=y, train=train,
                       valid=valid, test=test, bases=bases,
                       ica_steps=iters, ica_converged=converged)


def run_boolean_simplicity_benchmark(seed=17313, formula_seeds=12):
    """Preactivations of frozen gates are the targets. The Boolean sign is reported separately."""
    records=[]
    tasks=('DNF','CNF','parity_vote','dense_null')
    for case in iter_boolean_simplicity_cases(seed, formula_seeds):
        w,b,y=case['weights'],case['bias'],case['targets']
        data=[_bc_eval_variant(n,r,case['atoms'],w,b,y,case['train'],case['valid'],case['test'])
              for n,r in case['bases']]
        records.append(dict(task=case['task'],repeat=case['repeat'],atom_literals=case['terms'],
                            readout=w.tolist(),bias=b.tolist(),prevalence=(y>0).mean(0).tolist(),
                            ica_steps=case['ica_steps'],ica_converged=case['ica_converged'],variants=data))
    summary={}
    for family in tasks:
        trials=[r for r in records if r['task']==family]
        methods={}
        for name in ['semantic','relabel','sensor','pca','ica','readout_leak']:
            vals=[next(v for v in r['variants'] if v['basis']==name) for r in trials]
            mean=lambda x:float(np.mean(x))
            methods[name]=dict(
                alignment=mean([v['semantic_score'] for v in vals]),
                exact=mean([v['direct_support'] for v in vals]),
                k05=mean([v['budget']['0.05']['full_mean'] for v in vals]),
                k10=mean([v['budget']['0.10']['full_mean'] for v in vals]),
                k20=mean([v['budget']['0.20']['full_mean'] for v in vals]),
                heldout_error10=mean([v['budget']['0.10']['heldout_nrmse'] for v in vals]),
                heldout_pass10=mean([[e<=.10+1e-12 for e in v['budget']['0.10']['heldout_nrmse']] for v in vals]),
                effective=mean([v['effective_parents'] for v in vals]),
                rank=mean([v['rank'] for v in vals]))
        summary[family]=dict(methods=methods,ica_converged=sum(r['ica_converged'] for r in trials))
    return dict(seed=seed,replications=formula_seeds,summary=summary,records=records)


def boolean_threshold_counterexample():
    """Score-only and real-preactivation requirements for the very same frozen readout."""
    bits=((np.arange(256)[:,None]>>np.arange(8))&1).astype(float)
    signs=bits*2.-1.
    y=(signs[:,0]+signs[:,1:].sum(1)/30.)[:,None]
    assert np.array_equal(y[:,0]>0,bits[:,0].astype(bool))
    rng=np.random.default_rng(413); train,valid,test=np.split(rng.permutation(len(bits)),[128,192])
    return dict(exact_label_parents=1, positive_inputs=int((y>0).sum()),
                relative_rmse_one_parent=float(np.linalg.norm(signs[:,0,None]-y)/np.linalg.norm(y)),
                logit_budget=_bc_budget_fit(signs,y,train,valid,test))


def boolean_reuse_control(seed=17313,formula_seeds=12):
    """Freeze all bases before generating output tasks. Test previously unseen pairs."""
    from itertools import combinations
    results=[]
    for case in iter_boolean_simplicity_cases(seed,formula_seeds):
        if case['task'] not in ('DNF','CNF'):
            continue
        prev={tuple(np.nonzero(w)[0]) for w in case['weights']}
        independent=np.random.default_rng(89031+case['repeat'])
        targets=[t for t in combinations(range(8),2) if t not in prev]
        indicators=np.zeros((len(targets),8))
        for i,s in enumerate(targets):
            indicators[i,list(s)]=1
        atom=case['atoms']
        for taskbank,coefficients in [('new_clause_pairs',indicators),('unrelated_dense',independent.normal(size=indicators.shape))]:
            for name,rot in case['bases']:
                c=np.linalg.solve(rot,coefficients.T).T
                assert np.max(np.abs(atom@rot@c.T-atom@coefficients.T)) < 1e-8
                support=(np.abs(c)>1e-10*np.abs(c).max(1)[:,None]).sum(1)
                results.append(dict(family=case['task'],seed=case['repeat'],bank=taskbank,basis=name,
                                    old_tasks=len(case['weights']),new_tasks=len(coefficients),
                                    mean_exact_parents=float(np.mean(support))))
    return results


def boolean_input_locality(seed=17313, formula_seeds=12):
    """Compute the fewest raw bits needed to predict EACH feature on a uniform Boolean cube.

    Conditional means give the optimal squared error for every subset, allowing any
    function of those selected bits. The squared Walsh coefficients supported inside
    a subset sum to its explained variance. This measures input locality of an encoder
    coordinate, distinct from the affine parents of a C row downstream.
    """
    import numpy as np

    def squared_error_curve(truth, bits):
        count, width = bits.shape
        masks = np.arange(count)
        # iter_boolean_simplicity_cases enumerates raw assignments in binary order.
        bit_weights = 1 << np.arange(width)
        if count != 2**width or not np.array_equal(bits @ bit_weights, masks):
            raise ValueError('A complete cube in binary order is required.')
        signs = 1 - 2 * ((bits @ bits.T) % 2)
        coefficients = signs @ (truth - truth.mean(axis=0)) / count
        energy = coefficients**2
        # Subset zeta transform of the Walsh energy.
        for j in range(width):
            includes = (masks & (1 << j)) != 0
            energy[includes] += energy[masks[includes] ^ (1 << j)]
        variance = truth.var(axis=0)
        if np.any(variance <= 0):
            raise ValueError('Locality score requires nonconstant coordinates.')
        np.testing.assert_allclose(energy[-1], variance, rtol=1e-10, atol=1e-12)
        sizes = bits.sum(axis=1)
        return np.stack([np.maximum(0., 1.-energy[sizes == k].max(axis=0)/variance)
                         for k in range(width+1)])

    records = []
    for case in iter_boolean_simplicity_cases(seed, formula_seeds):
        if case['task'] == 'dense_null':
            continue
        for name, basis in case['bases']:
            truth = case['atoms'] @ basis
            curve = squared_error_curve(truth, case['bits'])
            ids = np.arange(len(truth))
            exact = np.stack([np.max(np.abs(truth - truth[ids ^ (1 << j)]), axis=0)
                              > 1e-10 * np.ptp(truth, axis=0)
                              for j in range(case['bits'].shape[1])]).sum(axis=0)
            if name == 'semantic':
                assert np.array_equal(exact, [len(term) for term in case['terms']])
            records.append(dict(family=case['task'], seed=case['repeat'], basis=name,
                                exact_raw_inputs=exact.tolist(),
                                effective_raw_inputs=(curve <= .10**2 + 1e-12).argmax(axis=0).tolist()))
    return records


"""Forward-network CNF experiment. No clause labels train the input dictionaries."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def _tc_fit_network(x, y, seed):
    """Train a genuine 8→8→8→2 two-ReLU MLP with full-batch L-BFGS and softmax CE."""
    shapes=[(8,8),(8,), (8,8),(8,), (8,2),(2,)]
    slices=np.cumsum([0]+[int(np.prod(shape)) for shape in shapes])
    def unpack(params):
        return [params[slices[i]:slices[i+1]].reshape(shape) for i,shape in enumerate(shapes)]
    def objective(params):
        w1,b1,w2,b2,w3,b3=unpack(params)
        h1=np.maximum(x@w1+b1,0.);h2=np.maximum(h1@w2+b2,0.)
        logits=h2@w3+b3
        row=np.arange(len(x)); normal=logsumexp(logits,axis=1)
        penalty=1e-5
        loss=np.mean(normal-logits[row,y])+.5*penalty*sum(np.sum(w*w) for w in (w1,w2,w3))
        dl=np.exp(logits-normal[:,None]);dl[row,y]-=1.;dl/=len(x)
        g2=(dl@w3.T)*(h2>0);g1=(g2@w2.T)*(h1>0)
        grads=[x.T@g1+penalty*w1,g1.sum(0),h1.T@g2+penalty*w2,
               g2.sum(0),h2.T@dl+penalty*w3,dl.sum(0)]
        return loss,np.concatenate([g.ravel() for g in grads])
    for attempt in range(12):
        rng=np.random.default_rng(seed+attempt)
        init=np.concatenate([rng.normal(size=s).ravel()*.4 if len(s)==2 else np.full(s,.05).ravel() for s in shapes])
        res=minimize(objective,init,jac=True,method='L-BFGS-B',
                     options=dict(maxiter=900,ftol=1e-10,gtol=5e-6,maxls=40))
        w1,b1,w2,b2,w3,b3=unpack(res.x)
        u1=x@w1+b1;h1=np.maximum(u1,0);u2=h1@w2+b2;h2=np.maximum(u2,0)
        logits=h2@w3+b3
        if np.array_equal(logits.argmax(1),y):
            return (dict(W1=w1.T,b1=b1,W2=w2.T,b2=b2,W3=w3.T,b3=b3),
                    dict(h1=h1,u2=u2,h2=h2,logits=logits,m2=u2>0),seed+attempt,res.nit)
    raise RuntimeError('None of the 12 prespecified network initialization attempts fit the CNF.')


def _tc_inputs(clauses):
    bits=((np.arange(256)[:,None]>>np.arange(8))&1).astype(np.float32)
    def literal(col):
        sign=not col.startswith('~')
        return bits[:,int(col.lstrip('~')[1:])]==int(sign)
    truth=np.column_stack([np.any(np.column_stack([literal(lit) for lit in c]),axis=1) for c in clauses])
    return bits,truth,np.all(truth,axis=1).astype(int)


def run_trained_cnf_benchmark(project, profile_function, summarize_profiles, seeds_per_case=48, workers=1):
    """Project supplies its SAE fit and matched design; profile_function scores the sparse paths."""
    cases, profiles=[],[]
    cnfs=[[['x0','~x4'],['~x2','x6']],
          [['~x0','x3'],['x1','~x7'],['~x2','~x5']],
          [['x0','~x6'],['~x1','x4'],['~x2','x7'],['x3','~x5']]]
    for i,clauses in enumerate(cnfs):
        bits,clause_true,y=_tc_inputs(clauses)
        w,ex,net_seed,iters=_tc_fit_network(1.5*bits.astype(float),y,78001+100*i)
        signed_fail=[[s[1:] if s.startswith('~') else '~'+s for s in c] for c in clauses]
        # A CNF clause's failure is a DNF conjunction of its negated literals.
        # Existing sign-aligned matching therefore gives the exact same score.
        for j,c in enumerate(signed_fail):
            assert np.array_equal(project.dnf_y(bits,[c]), (~clause_true[:,j]).astype(int))
        fit,other=np.array_split(np.random.default_rng(1743).permutation(len(y)),2)
        target={}
        for off,(stream,sign) in enumerate([('L2_POS',1),('L2_NEG',-1)]):
            h=np.maximum(sign*ex['u2'],0).astype(np.float32)
            params=project.train_matched_input_sae(h[fit],seed=79101+10*i+off)
            target[stream]={k:a.astype(np.float64) for k,a in params.items()}
            ex['gate_'+stream]=project.matched_sae_codes(h,params,8)>0
        c3=w['W3']@target['L2_POS']['P']
        maps=dict(w=w,p=target,C3=np.column_stack([c3,np.zeros_like(c3)]),
                  bC3=w['W3']@target['L2_POS']['d']+w['b3'])
        def one(seed):
            p=project.train_matched_input_sae(ex['h1'][fit],seed)
            z=project.matched_sae_codes(ex['h1'].astype(np.float32),p,8)
            row=project.matched_trial_metrics(bits,signed_fail,ex['h1'],ex,maps,z,p['P'],p['d'],fit,other)
            return dict(seed=int(seed),**row),profile_function(z.astype(float),ex,maps,p,fit,other,seed)
        all_seeds=range(81000+100*i,81000+100*i+seeds_per_case)
        if workers==1: records=[one(s) for s in all_seeds]
        else:
            import multiprocessing as mp
            if 'fork' not in mp.get_all_start_methods(): raise ValueError('Use workers=1 without fork.')
            global _TC_WORK
            _TC_WORK=one
            with mp.get_context('fork').Pool(workers) as pool:
                records=pool.map(_tc_trial_worker,all_seeds,chunksize=1)
        metrics,prof=zip(*records)
        name='CNF_'+str(len(clauses))+'clauses'
        cases.append(dict(name=name,clauses=clauses,net_seed=net_seed,iterations=int(iters),
                          full_truth_accuracy=float(np.mean(ex['logits'].argmax(1)==y)),positive_fraction=float(y.mean()),
                          weights={k:a.tolist() for k,a in w.items()},
                          train_ids=fit.tolist(),test_ids=other.tolist(),trials=list(metrics),
                          comparison=project.matched_sae_comparison(list(metrics))))
        profiles.append(dict(name=name,trials=list(prof)))
    return dict(cases=cases,profiles=profiles,summary=summarize_profiles(profiles,cases))


def _tc_trial_worker(seed):
    return _TC_WORK(seed)


"""Run fixed-budget transfer probes against true and matched rewired CNF clauses."""
import numpy as np


def run_cnf_transfer(cases, project, make_bank, transfer_trial, workers=1, rate_trial=None, rate_profile=None):
    output=[]
    for case in cases:
        bits=((np.arange(256)[:,None]>>np.arange(8))&1).astype(np.float32)
        w={k:np.asarray(v) for k,v in case['weights'].items()}
        h1=np.maximum(1.5*bits.astype(float)@w['W1'].T+w['b1'],0)
        teacher=np.maximum(h1@w['W2'].T+w['b2'],0)@w['W3'].T+w['b3']
        fit=np.asarray(case['train_ids'])
        held_out=np.asarray(case['test_ids'])
        old_metrics={r['seed']:r for r in case['trials']}
        pairs=case['comparison']['primary']['pairs']
        matched_seeds=[p[k] for p in pairs for k in ('high_seed','low_seed')]
        # Fit and assess new readouts using 64+64 assignments disjoint from the 128 used
        # to evaluate the alignment which labels the high/low groups. The unsupervised SAE
        # has previously used all of these 128 inputs with no external probe labels.
        labels,schema=make_bank(bits,case['clauses'],clause_gate='or')
        nctrl=max(i for i,op in schema)
        def trial(seed):
            params=project.train_matched_input_sae(h1[fit],seed)
            codes=project.matched_sae_codes(h1.astype(np.float32),params,8)
            out=transfer_trial(codes,labels,schema,fit,seed)
            if rate_trial is not None:
                fixed=rate_trial(codes,teacher,w,params,fit,held_out,rate_profile,seed,
                                 teacher_u2=h1@w['W2'].T+w['b2'])
                if (fixed['native_teacher_mismatches']!=old_metrics[seed]['teacher_errors']
                    or not np.isclose(fixed['native_teacher_logit_nrmse'],old_metrics[seed]['logit_nrmse'],rtol=1e-5,atol=1e-6)):
                    raise ValueError('Saved SAE fidelity and regenerated model do not match')
                out.update(fixed)
            return out
        if workers==1:
            trials=[trial(s) for s in matched_seeds]
        else:
            import multiprocessing as mp
            if 'fork' not in mp.get_all_start_methods(): raise ValueError('Use workers=1 without fork.')
            global _TC_PROBE
            _TC_PROBE=trial
            with mp.get_context('fork').Pool(workers) as pool:
                trials=pool.map(_tc_probe_worker,matched_seeds,chunksize=1)
        output.append(dict(name=case['name'],rewired_banks=nctrl,trials=trials))
    return output


def _tc_probe_worker(seed):
    return _TC_PROBE(seed)


def summarize_cnf_transfer(cases,studies):
    summary=[]
    for case,study in zip(cases,studies,strict=True):
        assert case['name']==study['name']
        pairs=case['comparison']['primary']['pairs']
        data={t['seed']:{(e['family'],e['bank']):np.asarray(e['error']) for e in t['records']} for t in study['trials'] if 'records' in t}
        for family in ('affine','boolean'):
            for bank in ('true','rewired','true_minus_rewired'):
                def get(s):
                    if bank=='true_minus_rewired':
                        return data[s][family,'true']-data[s][family,'rewired']
                    return data[s][family,bank]
                hi=np.array([get(p['high_seed']) for p in pairs]);lo=np.array([get(p['low_seed']) for p in pairs])
                delta=hi-lo
                boot=np.random.default_rng(1634).integers(len(pairs),size=(5000,len(pairs)))
                confidence=np.quantile(delta[boot].mean(1),[.025,.975],axis=0).T
                summary.append(dict(network=case['name'],family=family,bank=bank,n=len(pairs),
                                    low=lo.mean(0).tolist(),high=hi.mean(0).tolist(),delta=delta.mean(0).tolist(),
                                    confidence=confidence.tolist()))
    return summary


"""Exact small-width readout frontiers on held-out digits and wine data.

The training set fits the fixed MLP, unsupervised feature encoders, and all sparse
readouts. Validation chooses the cardinality of each output's readout. The test
split is used only after coefficients and supports have been selected.
"""
import itertools
import warnings

import numpy as np


def _real_frontier_bases(train_hidden, teacher_weights, seed, n_rotations):
    from scipy.linalg import null_space
    from sklearn.decomposition import FastICA
    from sklearn.exceptions import ConvergenceWarning

    n, width = train_hidden.shape
    gram = train_hidden.T @ train_hidden / n
    vals, vecs = np.linalg.eigh(gram)
    if vals.min() <= 1e-12 * vals.max():
        raise ValueError("The real-data benchmark requires a full-rank hidden state.")
    principal = vecs[:, ::-1]
    whitener = principal / np.sqrt(vals[::-1])
    whitened = train_hidden @ whitener

    # FastICA models the centered, already whitened training rows.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        ica = FastICA(whiten=False, algorithm="parallel", random_state=seed,
                      max_iter=3000, tol=1e-4).fit(whitened)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    bases = {"native": np.eye(width), "pca": principal,
             "ica": whitener @ ica.components_.T}
    rng = np.random.default_rng(seed + 4999)

    def haar():
        q, r = np.linalg.qr(rng.normal(size=(width, width)))
        return q * np.where(np.diag(r) >= 0., 1., -1.)

    for i in range(n_rotations):
        bases[f"rotated_{i:02d}"] = haar()
        bases[f"white_rotated_{i:02d}"] = whitener @ haar()
    perm = rng.permutation(width)
    scales = rng.choice([-1., 1.], size=width) * np.geomspace(.2, 5., width)
    bases["signed_scaled_permutation"] = np.eye(width)[:, perm] * scales
    if np.linalg.matrix_rank(teacher_weights) != teacher_weights.shape[1]:
        raise ValueError("Output-aligned control needs independent target rows.")
    # Circular diagnostic. It explicitly installs the answers as features.
    bases["output_aligned"] = np.column_stack((teacher_weights, null_space(teacher_weights.T)))
    return bases, converged


def _best_fixed_width_readouts(xfit, yfit):
    """Find training-optimal affine supports at every cardinality, independently per target."""
    n, width = xfit.shape
    n_targets = yfit.shape[1]
    gram = xfit.T @ xfit / n
    cross = xfit.T @ yfit / n
    variance = np.mean(yfit ** 2, axis=0)
    paths = np.zeros((width + 1, width, n_targets))
    selected = [[[] for _ in range(n_targets)] for _ in range(width + 1)]
    for k in range(1, width + 1):
        supports = np.asarray(list(itertools.combinations(range(width), k)), dtype=np.int64)
        subgram = gram[supports[:, :, None], supports[:, None, :]]
        subcross = cross[supports]
        # Full-rank input covariance implies each principal submatrix is positive definite.
        solutions = np.linalg.solve(subgram, subcross)
        mse = variance - np.einsum("skt,skt->st", subcross, solutions)
        winners = np.argmin(mse, axis=0)
        for j, winner in enumerate(winners):
            chosen = supports[winner]
            paths[k, chosen, j] = solutions[winner, :, j]
            selected[k][j] = chosen.tolist()
    return paths, selected


def _real_basis_metrics(x, target, baseline_logits, labels, groups, basis, tail,
                        downstream_bias, accuracy, tolerances, teacher_weights):
    train, val, test = groups
    # All dictionary coordinate scales, offsets, and reference variances use training data.
    z = x @ basis
    z -= z[train].mean(axis=0)
    scale = np.sqrt(np.mean(z[train] ** 2, axis=0))
    z /= scale
    center = target[train].mean(axis=0)
    yc = target - center
    sd = np.std(yc[train], axis=0)
    path, supports = _best_fixed_width_readouts(z[train], yc[train])
    preds = np.einsum("nd,kdt->knt", z, path) + center
    rms = np.square((preds - target[None]) / sd)
    val_rmse = np.sqrt(rms[:, val].mean(axis=1))
    test_rmse = np.sqrt(rms[:, test].mean(axis=1))
    max_exact_drift = float(np.max(np.abs(preds[-1] - target)))
    if max_exact_drift > 1e-7 * max(1., np.max(np.abs(target))):
        raise AssertionError(f"Dense readout changed the original computation by {max_exact_drift:g}")
    nq = target.shape[1]
    rows = np.arange(nq)
    # Effective number of parents in the native dense C, from squared RMS contributions.
    dense = np.linalg.solve(basis, teacher_weights) * scale[:, None]
    mass = dense ** 2
    p = mass / mass.sum(axis=0)
    eff = np.exp(-np.sum(p * np.log(np.maximum(p, np.finfo(float).tiny)), axis=0))
    structural = np.abs(dense) > (1e-10 * np.abs(dense).max(axis=0, keepdims=True))
    validation_profiles = []
    for tol in tolerances:
        chosen = np.argmax(val_rmse <= tol, axis=0)
        if not np.all(val_rmse[chosen, rows] <= tol):
            raise AssertionError("Full-width exact readout missed the validation threshold")
        predicted_target = preds[chosen, :, rows].T
        student_logits = np.tanh(predicted_target[test]) @ tail + downstream_bias
        validation_profiles.append({
            "tolerance": float(tol), "parents": chosen.tolist(), "total_edges":int(chosen.sum()),
            "test_nrmse_rows":test_rmse[chosen, rows].tolist(),
            "val_nrmse_rows":val_rmse[chosen, rows].tolist(),
            "test_rows_within_tolerance":int(np.sum(test_rmse[chosen, rows] <= tol)),
            "test_mean_normalized_mse":float(np.mean(test_rmse[chosen, rows]**2)),
            "test_teacher_agreement":float(np.mean(student_logits.argmax(1) == baseline_logits[test].argmax(1))),
            "test_task_accuracy":float(np.mean(student_logits.argmax(1) == labels[test])),
            "selected_supports":[supports[k][i] for i,k in enumerate(chosen)],
        })
    partial_k = max(2, x.shape[1] // 3)
    return dict(effective_dense_parents=eff.tolist(), dense_coefficient_edges=int(structural.sum()),
                dense_max_abs_error=max_exact_drift, dense_accuracy=accuracy, profiles=validation_profiles,
                fixed_budget_k=partial_k, fixed_budget_test_nrmse=float(np.sqrt(np.mean(test_rmse[partial_k]**2))),
                validation_nrmse_path=val_rmse.tolist(), test_nrmse_path=test_rmse.tolist())


def real_parent_cases(seeds=(571, 947, 1433), n_rotations=8):
    """Yield reproducible splits, coordinate maps and the original MLP computation."""
    from sklearn.datasets import load_digits, load_wine
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        for dataset, loader in (("digits", load_digits), ("wine", load_wine)):
            data = loader()
            labels = data.target
            for seed in seeds:
                ids = np.arange(len(labels))
                train, remainder = train_test_split(ids, train_size=.6, random_state=seed, stratify=labels)
                val, test = train_test_split(remainder, test_size=.5, random_state=seed+121, stratify=labels[remainder])
                groups = train, val, test
                x = StandardScaler().fit(data.data[train]).transform(data.data)
                hidden_sizes = (8,6) if dataset == "digits" else (6,)
                clf = MLPClassifier(hidden_layer_sizes=hidden_sizes, activation="tanh", solver="lbfgs",
                                    alpha=1., max_iter=1600, max_fun=24000, random_state=seed)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    clf.fit(x[train], labels[train])
                training_converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
                if dataset == "digits":
                    hidden = np.tanh(x @ clf.coefs_[0] + clf.intercepts_[0])
                else:
                    hidden = x
                w = clf.coefs_[-2]
                target = hidden @ w + clf.intercepts_[-2]
                tail, bias = clf.coefs_[-1], clf.intercepts_[-1]
                baseline_logits = np.tanh(target) @ tail + bias
                if not np.array_equal(baseline_logits.argmax(1), clf.predict(x)):
                    raise AssertionError("Native network readout differs")
                accuracy = float(np.mean(labels[test] == baseline_logits[test].argmax(1)))
                hidden_center = hidden[train].mean(axis=0)
                hidden_scale = hidden[train].std(axis=0)
                standardized = (hidden - hidden_center) / hidden_scale
                bases, ica_converged = _real_frontier_bases(standardized[train], w * hidden_scale[:,None],
                                                            seed, n_rotations)
                yield dict(dataset=dataset, seed=int(seed), groups=groups, labels=labels, x=standardized,
                           teacher_weights=w * hidden_scale[:, None], teacher_bias=hidden_center @ w + clf.intercepts_[-2],
                           target=target, baseline_logits=baseline_logits, tail=tail, bias=bias,
                           accuracy=accuracy, mlp_converged=training_converged, ica_converged=ica_converged, bases=bases)


def real_parent_benchmark(seeds=(571, 947, 1433), n_rotations=8, tolerances=(.05, .10, .20)):
    """Run the complete prespecified fixed-computation benchmark, returning JSON-compatible metrics."""
    cases = []
    for data in real_parent_cases(seeds, n_rotations):
        dataset, seed, groups, labels = (data[k] for k in ('dataset', 'seed', 'groups', 'labels'))
        standardized, target, baseline_logits = (data[k] for k in ('x', 'target', 'baseline_logits'))
        tail, bias, bases, accuracy = (data[k] for k in ('tail', 'bias', 'bases', 'accuracy'))
        training_converged, ica_converged = data['mlp_converged'], data['ica_converged']
        scores = {}
        for name, basis in bases.items():
            scores[name] = _real_basis_metrics(standardized, target, baseline_logits, labels, groups,
                                               basis, tail, bias, accuracy, tolerances, data["teacher_weights"])
        orig, perm = scores['native'], scores['signed_scaled_permutation']
        for a,b in zip(orig['profiles'], perm['profiles']):
            if a['parents'] != b['parents'] or not np.allclose(a['test_nrmse_rows'], b['test_nrmse_rows']):
                raise AssertionError("Scales, signs, or labels changed the measured functional sparsity")
        for profile in scores['output_aligned']['profiles']:
            if not all(k==1 for k in profile['parents']) or max(profile['test_nrmse_rows'])>1e-7:
                raise AssertionError("Circular output-aligned control must have exact single-parent readouts")
        cases.append(dict(dataset=dataset, seed=int(seed), width=int(standardized.shape[1]),
                          outputs=int(target.shape[1]), splits=[len(s) for s in groups],
                          accuracy=accuracy, mlp_converged=training_converged, ica_converged=ica_converged,
                          dictionaries=scores))
    return dict(protocol_version=1, primary_tolerance=.1, cases=cases)


def real_guardband_benchmark(seeds=(2027, 3011, 4003, 5009, 6007)):
    """Follow-up with five new splits to check held-out delivery of the 0.10 fidelity target."""
    thresholds = (.075, .10)
    result = real_parent_benchmark(seeds=seeds, n_rotations=2, tolerances=thresholds)
    summary = []
    for dataset in ('digits', 'wine'):
        cases = [case for case in result['cases'] if case['dataset'] == dataset]
        for name in ('native', 'pca', 'ica', 'rotated_00', 'white_rotated_00'):
            for idx, threshold in enumerate(thresholds):
                rows = [case['dictionaries'][name]['profiles'][idx] for case in cases]
                errors = np.concatenate([r['test_nrmse_rows'] for r in rows])
                summary.append(dict(dataset=dataset, dictionary=name, validation_threshold=threshold,
                                    test_threshold=.1, splits=len(cases), passing_test_rows=int((errors <= .1).sum()),
                                    test_rows=len(errors), mean_edges=float(np.mean([r['total_edges'] for r in rows])),
                                    mean_test_nrmse=float(errors.mean())))
    return dict(seeds=list(seeds), results=summary)


def _transfer_target_banks(case):
    """New readouts on the same fixed input features, independent of the donor basis."""
    from sklearn.linear_model import LogisticRegression
    train = case['groups'][0]
    x, labels = case['x'], case['labels']
    tasks = {f'class_{label}': labels == label for label in np.unique(labels)}
    if case['dataset'] == 'digits':
        tasks['even'] = labels % 2 == 0
        tasks['at_least_five'] = labels >= 5
    weights, intercepts = [], []
    for binary in tasks.values():
        model = LogisticRegression(C=1., solver='lbfgs', tol=1e-9, max_iter=3000).fit(x[train], binary[train])
        weights.append(model.coef_[0])
        intercepts.append(model.intercept_[0])
    yield 'original', case['teacher_weights'], case['teacher_bias'], None
    yield 'new_class_heads', np.asarray(weights).T, np.asarray(intercepts), np.column_stack(list(tasks.values()))

    # Label-free, unrelated readouts are isotropic in training-whitened feature space.
    gram = x[train].T @ x[train] / len(train)
    vals, axes = np.linalg.eigh(gram)
    whitener = axes / np.sqrt(vals)
    rng = np.random.default_rng(case['seed'] + 91721)
    directions = rng.normal(size=(x.shape[1], 24))
    directions /= np.linalg.norm(directions, axis=0)
    yield 'unrelated_isotropic', whitener @ directions, np.zeros(24), None


def real_transfer_benchmark(seeds=(571,947,1433), n_rotations=3, rate_function=None):
    """Test donor-constructed input dictionaries on new task families and independent readouts.

    Supply affine_rate_profile to also measure conditional bits for each NEW scalar
    readout separately. Previously measured donor-layer communication is not charged
    to these new tasks. Each scalar head constitutes one new computation.
    """
    from math import comb
    cases = []
    for case in real_parent_cases(seeds, n_rotations):
        tr,va,te = case['groups']
        banks = {}
        for bank, teacher, bias, task_labels in _transfer_target_banks(case):
            target = case['x'] @ teacher + bias
            center = target[tr].mean(axis=0)
            sd = target[tr].std(axis=0)
            yc = target - center
            results = {}
            for name, basis in case['bases'].items():
                if name == 'signed_scaled_permutation':
                    continue
                z = case['x'] @ basis
                c = np.linalg.solve(basis, teacher).T
                np.testing.assert_allclose(z @ c.T + bias, target, rtol=1e-8, atol=1e-8)
                centered = z / np.sqrt(np.mean(z[tr]**2, axis=0))
                centered -= centered[tr].mean(axis=0)
                path, _ = _best_fixed_width_readouts(centered[tr], yc[tr])
                pred = np.einsum('nd,kdt->knt', centered, path) + center
                rmse = ((pred-target[None,:,:])/sd)**2
                val_err = np.sqrt(rmse[:,va].mean(axis=1))
                rows = np.arange(len(sd))
                cardinality = np.argmax(val_err <= .075, axis=0)
                assert np.all(val_err[cardinality, rows] <= .075)
                fitted = pred[cardinality, :, rows].T
                test_err = np.sqrt(np.mean(((fitted[te] - target[te]) / sd) ** 2, axis=0))
                result = dict(parents=cardinality.tolist(), test_nrmse=test_err.tolist(),
                              validation_nrmse=val_err[cardinality, rows].tolist(),
                              passing_outputs=int(np.sum(test_err <= .10)))
                # A raw sparse row packet accepts refitted values. Its 2-bit
                # row type, float32 intercept, support size/rank and float32
                # weights use the same language as the unrefitted rowwise codec.
                # Calibration moments are shared side information in both codes.
                width = centered.shape[1]
                fp32_path = path.astype(np.float32).astype(np.float64)
                fp32_pred = (np.einsum('nd,kdt->knt', centered, fp32_path)
                             + center.astype(np.float32).astype(np.float64))
                fp32_loss = ((fp32_pred-target[None,:,:])/sd)**2
                fp32_val = np.sqrt(fp32_loss[:,va].mean(axis=1))
                counts = np.argmax(fp32_val<=.07, axis=0)
                if np.any(fp32_val[counts, rows] > .07):
                    raise ValueError('The full float32 support missed the readout tolerance.')
                fp32_test = np.sqrt(fp32_loss[:,te].mean(axis=1))[counts, rows]
                result['refitted_raw32'] = [
                    dict(parents=int(k), bits=2+2+32+width.bit_length()+(comb(width,int(k))-1).bit_length()+32*int(k),
                         validation_nrmse=float(fp32_val[k,j]),test_nrmse=float(fp32_test[j]),
                         pass_test=bool(fp32_test[j]<=.10)) for j,k in enumerate(counts)]
                if task_labels is not None:
                    result['teacher_task_accuracy'] = float(np.mean((target[te]>=0)==task_labels[te]))
                    result['agreement_with_teacher'] = float(np.mean((fitted[te]>=0)==(target[te]>=0)))
                if rate_function is not None:
                    # Compute each head's conditional readout codelength independently. Avoid
                    # giving the 24 independent target tasks an artificial shared model.
                    result['rate_rows'] = [rate_function(z,c[j:j+1],bias[j:j+1],tr,va,te,
                                                          tolerances=(.1,),safety=.70)[0] for j in rows]
                    best = []
                    for raw, direct in zip(result['refitted_raw32'], result['rate_rows']):
                        if direct['bits'] is None or ((raw['bits'], raw['validation_nrmse'])
                                                     < (direct['bits'], direct['validation_worst'])):
                            best.append(dict(method='refitted_raw32', bits=raw['bits'], test_pass=raw['pass_test'],
                                             validation_nrmse=raw['validation_nrmse'], test_nrmse=raw['test_nrmse']))
                        else:
                            best.append(dict(method='original_coefficients', bits=direct['bits'], test_pass=direct['test_pass'],
                                             validation_nrmse=direct['validation_worst'], test_nrmse=direct['test_worst']))
                    result['best_rate_rows'] = best
                    if task_labels is not None:
                        # Additional decision-preserving endpoint, with identical choices
                        # on all validation labels, and both metrics reported on test.
                        fp32_v_dis = np.mean((fp32_pred[:,va]>=0) != (target[None,va]>=0), axis=1)
                        fp32_t_dis = np.mean((fp32_pred[:,te]>=0) != (target[None,te]>=0), axis=1)
                        fp32_t = np.sqrt(fp32_loss[:,te].mean(axis=1))
                        decision_rows = []
                        for j in rows:
                            direct = rate_function(z,c[j:j+1],bias[j:j+1],tr,va,te,
                                                   tolerances=(.1,),safety=.70,decision=lambda t:t>=0,
                                                   target=target[:,j:j+1],max_disagreement=0.)[0]
                            candidates = np.flatnonzero((fp32_val[:,j]<=.07) & (fp32_v_dis[:,j]==0))
                            if not len(candidates):
                                decision_rows.append(direct)
                                continue
                            k = int(candidates[0])
                            nbits = 2+2+32+width.bit_length()+(comb(width,k)-1).bit_length()+32*k
                            if (nbits,fp32_val[k,j]) < (direct['bits'],direct['validation_worst']):
                                decision_rows.append(dict(bits=nbits, kind='refitted_raw32', validation_worst=float(fp32_val[k,j]),
                                                          test_worst=float(fp32_t[k,j]),decision_disagreement=float(fp32_t_dis[k,j]),
                                                          test_pass=bool(fp32_t[k,j]<=.10 and fp32_t_dis[k,j]==0)))
                            else:
                                decision_rows.append(direct)
                        result['decision_rate_rows'] = decision_rows
                results[name] = result
            banks[bank] = results
        cases.append(dict(dataset=case['dataset'], seed=case['seed'], targets=banks))
    return dict(protocol=dict(tolerance=.10, validation_target=.075, unrelated_outputs=24,
                              rate_target=.10, rate_validation_factor=.70), cases=cases)


import json
from pathlib import Path
import numpy as np

def run_readout_coding_study():
    tol=(.01,.05,.10,.20)
    records=[]
    for case in iter_boolean_simplicity_cases(formula_seeds=12):
        atom,w,b=(case[k] for k in ('atoms','weights','bias'))
        for method,R in case['bases']:
            C=np.linalg.solve(R,w.T).T
            # Synthetic bases carry declared units inherited from the planted coordinate system.
            # For changed scalings of an existing coordinate, its declared unit changes with it.
            points=affine_rate_profile(atom@R,C,b,case['train'],case['valid'],case['test'],tol,
                                       units=np.ones(R.shape[1]),finite_domain=True,decision=lambda y:y>1e-10)
            records.append(dict(family=case['task'],seed=case['repeat'],basis=method,rate=points))
    for c in real_parent_cases(n_rotations=3):
        for method,R in c['bases'].items():
            C=np.linalg.solve(R,c['teacher_weights']).T
            decision=lambda v:(np.tanh(v)@c['tail']+c['bias']).argmax(1)
            points=affine_rate_profile(c['x']@R,C,c['teacher_bias'],*c['groups'],tol,decision=decision)
            records.append(dict(family=c['dataset'],seed=c['seed'],basis=method,rate=points))
    # A repeated dot product versus an equally dense unstructured one, with identical shape.
    rng=np.random.default_rng(7329)
    z=rng.normal(size=(1024,16))
    ids=np.array_split(rng.permutation(len(z)),[512,768])
    c=rng.normal(size=(8,16))
    for name,M in [('independent_dense',c),('shared_direction',c[0][None,:]*rng.normal(size=(8,1))),
                   ('equal_magnitude',rng.choice([-1.,1.],size=c.shape))]:
        b=rng.normal(size=8)
        result=affine_rate_profile(z,M,b,*ids,tol,units=np.ones(16))
        records.append(dict(family='dense_structure',seed=7329,basis=name,rate=result))
    return records


"""Check how the conditional code responds to feature units and Boolean decision margins."""
import numpy as np


def run_codec_unit_margin_sensitivity(case_iterator, rate_fn, formula_seeds=12):
    results = []
    for case in case_iterator(formula_seeds=formula_seeds):
        atom, w = case['atoms'], case['weights']
        bias = case['bias']
        raw_scores = atom @ w.T
        nearby = []
        for row in raw_scores.T:
            values = np.unique(row)
            gaps = (values[:-1] + values[1:]) / 2
            nearby.append(-gaps[np.argmin(abs(gaps - np.median(row)))])
        for name, basis in case['bases']:
            codes = atom @ basis
            coef = np.linalg.solve(basis, w.T).T
            variants = [('training_RMS', bias, None, True)]
            if case['task'] == 'dense_null':
                units = np.ones(len(coef.T))
                variants += [('analog_only', bias, units, False), ('midgap_decisions', np.array(nearby), units, True)]
            for variant, b, units, require_labels in variants:
                def decide(t):
                    return t > 1e-10
                row = rate_fn(codes,coef,b,case['train'],case['valid'],case['test'],tolerances=(.1,),
                              finite_domain=True,units=units,decision=decide if require_labels else None)[0]
                results.append(dict(case=case['task'],seed=case['repeat'],basis=name,variant=variant,
                                    zero_margin_fraction=float(np.mean(abs(raw_scores+b) < 1e-10)),
                                    **row))
    return results


C_STUDY_SUITES = ('controlled', 'real', 'trained-cnf', 'archived-dnf', 'exact-dnf', 'coding')


def run_c_simplicity_study(suite, destination, blind_pack=None, private_pack=None,
                           replica_pack=None, matched_results=None, workers=1):
    """Reproduce the frozen-readout, parent-budget and downstream reuse experiments."""
    import platform
    from importlib.metadata import version
    from types import SimpleNamespace
    from tempfile import NamedTemporaryFile
    from threadpoolctl import threadpool_limits
    ref = SimpleNamespace(**{key: globals()[key] for key in (
        'dnf_y', 'train_matched_input_sae', 'matched_sae_codes', 'matched_trial_metrics',
        'matched_sae_comparison', 'load_saved_dnf_state', 'matched_replica_teachers')})
    if suite != 'all' and suite not in C_STUDY_SUITES:
        raise ValueError(f'Unknown suite. Choose a member of {C_STUDY_SUITES} or all.')
    selected = list(C_STUDY_SUITES) if suite == 'all' else [suite]
    archive_paths = dict(blind_pack=blind_pack, private_pack=private_pack,
                         replica_pack=replica_pack, matched_results=matched_results)
    out = Path(destination)
    if any(s in selected for s in ('archived-dnf', 'exact-dnf')):
        missing = [k for k, v in archive_paths.items() if v is None or not Path(v).is_file()]
        if missing:
            raise ValueError('Provide these existing DNF archives: ' + ', '.join(missing))
        if any(Path(p).resolve() == out.resolve() for p in archive_paths.values()):
            raise ValueError('Choose an output ZIP distinct from the input archives.')
    if workers < 1:
        raise ValueError('workers must be positive')
    skipped = {}
    compiler = any(shutil.which(name) for name in ('c++', 'g++', 'clang++'))
    if 'trained-cnf' in selected and not compiler:
        skipped['exact-cnf'] = 'No C++17 compiler available for supplementary finite-cube certificates.'
    if 'exact-dnf' in selected and not compiler:
        if suite != 'all':
            raise RuntimeError('The exact finite-cube DNF sweep requires a C++17 compiler on PATH.')
        selected.remove('exact-dnf')
        skipped['exact-dnf'] = 'No C++17 compiler on PATH for the exact finite-cube subset sweep.'
    libraries = ['numpy', 'scipy', 'threadpoolctl']
    if any(group in selected for group in ('real', 'coding')):
        libraries.append('scikit-learn')
    manifest = {
        'suite':suite, 'executed':selected, 'skipped':skipped,
        'environment':dict(python=platform.python_version(), **{k:version(k) for k in libraries}),
        'input_archives':{k:Path(v).name for k,v in archive_paths.items() if v is not None},
        'methods':{
            'literal_rate':'Upper bound from a finite family of decodable affine row/matrix messages, conditional on axes, calibration moments and units. Bits include intercepts, support and coefficient payloads.',
            'parent_profile':'Smallest discovered parent support per fixed target and distortion level. Boolean controls enumerate every support. Archive profiles exhaust sizes 0 through 3 then extend greedily; exact-dnf certifies full-cube supports separately.',
            'task_transfer':'Freeze dictionaries before testing different readouts. Neural DNF and CNF compare true and signed-literal-rewired task banks. Fit each probe on 64 assignments and score on 64 others; these 128 precede and are disjoint from the frozen recovery evaluation half.',
            'split_note':'Finite Boolean cubes permit complete enumeration; out-of-sample results and finite-domain scores are labeled separately. Non-Boolean test sets are reserved for evaluation.',
            'canonical_protocol':'Fixed-affine C2 targets and actual W2 targets are reported separately. Within-teacher comparisons keep the original activity- and fidelity-matched pairs.'
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with threadpool_limits(limits=1), zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as package:
            def put(name, data):
                package.writestr(name, json.dumps(data, default=serial, allow_nan=False))
            put('study_manifest.json', manifest)
            if 'controlled' in selected:
                samples = run_boolean_simplicity_benchmark()
                samples['binary_vs_logit'] = boolean_threshold_counterexample()
                put('controlled_boolean.json', samples)
                put('heldout_clause_tasks.json', boolean_reuse_control())
                put('boolean_input_locality.json', boolean_input_locality())
            if 'real' in selected:
                put('real_parent_profiles.json', real_parent_benchmark())
                put('real_validation_check.json', real_guardband_benchmark())
                put('real_transfer.json', real_transfer_benchmark(rate_function=affine_rate_profile))
            if 'coding' in selected:
                put('readout_coding.json', run_readout_coding_study())
                put('coding_sensitivity.json', run_codec_unit_margin_sensitivity(iter_boolean_simplicity_cases, affine_rate_profile))
            if 'trained-cnf' in selected:
                cnf = run_trained_cnf_benchmark(ref, _trial_sufficiency, summarize_archived_profiles, workers=workers)
                put('trained_cnf.json',cnf)
                if compiler:
                    put('exact_cnf_profiles.json', run_exact_cnf_study(cnf['cases'], ref, workers))
                paired = run_cnf_transfer(cnf['cases'],ref,make_transfer_bank,archive_transfer_trial,workers=workers,
                                          rate_trial=score_fixed_code_trial,rate_profile=affine_rate_profile)
                put('trained_cnf_transfer.json',dict(studies=paired,summary=summarize_cnf_transfer(cnf['cases'],paired),
                                                      rate_summary=summarize_fixed_code_rate(paired,cnf['cases']),
                                                      teacher_rate_summary=summarize_teacher_code_rate(paired,cnf['cases']),
                                                      strict_teacher_rate_summary=summarize_teacher_code_rate(paired,cnf['cases'],max_disagreement=0.)))
            if 'archived-dnf' in selected:
                with zipfile.ZipFile(matched_results) as bundle:
                    cases = json.loads(bundle.read('matched_analysis.json'))
                observations = archived_simplicity_suite(blind_pack,private_pack,replica_pack,matched_results,
                                                         ref,affine_rate_profile,workers=workers)
                put('archived_dnf.json', observations)
                put('archived_parent_summary.json', summarize_archived_profiles(observations,cases))
                put('archived_rate_summary.json', summarize_fixed_code_rate(observations,cases))
                put('archived_transfer_summary.json', summarize_cnf_transfer(cases,observations))
                put('archived_teacher_rate.json', summarize_teacher_code_rate(observations,cases))
                put('archived_teacher_rate_strict.json', summarize_teacher_code_rate(observations,cases,max_disagreement=0.))
            if 'exact-dnf' in selected:
                result = run_exact_parent_study(blind_pack,private_pack,replica_pack,matched_results,ref,workers)
                put('exact_profiles.json', result)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


# %% Exact dictionary learning from Boolean decisions
from itertools import combinations, product
import math
import numpy as np


def _blind_lut_catalogue(inputs):
    """All one- and two-bit nonconstant features, with complements folded into the readout."""
    x = np.asarray(inputs, dtype=bool)
    n = x.shape[1]
    names = [('input', j) for j in range(n)]
    cols = [x[:, i] for i in range(n)]
    for j, k in combinations(range(n), 2):
        address = 2*x[:, j].astype(int) + x[:, k]
        for table in (2, 4, 6, 8, 14):
            names.append(('lut', j, k, table))
            cols.append(((table >> address) & 1).astype(bool))
    return names, np.column_stack(cols)


def _blind_packed(column):
    return int.from_bytes(np.packbits(column, bitorder='little').tobytes(), 'little')


def _blind_logic_programs(features, labels, max_or_parents=3):
    """Enumerate exact OR/AND heads through max_or_parents and XOR heads through arity 3."""
    if max_or_parents not in (3,4):
        raise ValueError('The two-bit arity field permits up to four parents.')
    n = len(features)
    mask = (1 << n)-1
    base = [_blind_packed(col) for col in features.T]
    Y = [_blind_packed(col) for col in labels.T]
    signed = [(i, neg, w ^ (mask if neg else 0))
              for i,w in enumerate(base) for neg in (0,1)]
    pair_xor = {}
    for i,j in combinations(range(len(base)),2):
        pair_xor.setdefault(base[i] ^ base[j], []).append((i,j))
    tasks = []
    for out in Y:
        opts = {}
        for invert in (0,1):
            wanted = out ^ (mask if invert else 0)
            eligible = [(i,neg,w) for i,neg,w in signed if w and w & ~wanted == 0]
            for arity in range(1,max_or_parents+1):
                for group in combinations(eligible, arity):
                    cover = 0
                    ids = tuple(a[0] for a in group)
                    if len(set(ids)) != arity or any(set(short) <= set(ids) for short in opts if len(short)<arity):
                        continue
                    for _,_,term in group:
                        cover |= term
                    if cover == wanted:
                        opts.setdefault(ids, ('or', invert, tuple(a[1] for a in group)))
            for i,j in pair_xor.get(wanted, []):
                opts.setdefault((i,j), ('xor', invert, (0,0)))
            for k,w in enumerate(base):
                for i,j in pair_xor.get(wanted^w, []):
                    if j<k:
                        opts.setdefault((i,j,k), ('xor', invert, (0,0,0)))
        # Any proper subset fitting this same task dominates the larger support.
        smaller=set(opts)
        result=[(ids,*opts[ids]) for ids in sorted(opts,key=lambda a:(len(a),a))
                if not any(sub in smaller for k in range(1,len(ids)) for sub in combinations(ids,k))]
        tasks.append(result)
    return tasks


def _fit_blind_logic(x_fit, y_fit, seed, capacity=16, audit_optima=True, max_or_parents=3):
    """Select the least-bit joint dictionary and heads at zero empirical label distortion."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
    names, phi = _blind_lut_catalogue(x_fit)
    tasks = _blind_logic_programs(phi,y_fit,max_or_parents)
    n = len(names)
    dict_id_bits = (n-1).bit_length()
    slot_bits = (capacity-1).bit_length()
    by_task = []
    all_heads = []
    for options in tasks:
        if not options:
            return dict(feasible=False,unrepresented_tasks=sum(not opts for opts in tasks))
        by_task.append(list(range(n+len(all_heads), n+len(all_heads)+len(options))))
        all_heads += options
    n_vars=n+len(all_heads)
    rows=1+len(tasks)+sum(len(opt[0]) for opt in all_heads)
    A=lil_matrix((rows,n_vars),dtype=float)
    lb=np.full(rows,-np.inf); ub=np.zeros(rows)
    A[0,:n]=1;ub[0]=capacity
    row=1
    for ids in by_task:
        A[row,ids]=1;lb[row]=ub[row]=1;row+=1
    costs=np.zeros(n_vars);costs[:n]=dict_id_bits
    for h,(ids,*_) in enumerate(all_heads,n):
        costs[h]=4+len(ids)*(slot_bits+1)
        for fid in ids:
            A[row,h]=1; A[row,fid]=-1;row+=1
    # Integer objective has unit gaps. This bounded seed-dependent term breaks ties only.
    tie=np.random.default_rng(seed).uniform(0,.1/n_vars,n_vars)
    constraints=LinearConstraint(A.tocsr(),lb,ub)
    def solve(upper):
        return milp(costs+tie,integrality=np.ones(n_vars),bounds=Bounds(0.,upper),
                    constraints=constraints,options={'mip_rel_gap':0.})
    sol=solve(1.)
    if not sol.success:
        if sol.status==2:return dict(feasible=False,unrepresented_tasks=0)
        raise RuntimeError(sol.message)
    keep=sol.x>.5
    heads=[all_heads[next(idx for idx in ids if keep[idx])-n] for ids in by_task]
    selected=np.flatnonzero(keep[:n])
    exclusions=[]
    if audit_optima:
        # No concept annotations: exclude one chosen coordinate and re-solve the same MILP.
        best_cost=round(costs@keep)
        for fid in selected:
            upper=np.ones(n_vars);upper[fid]=0.
            alternative=solve(upper)
            if alternative.success:
                gap=round(costs@(alternative.x>.5))-best_cost
                assert gap>=0
            elif alternative.status==2:
                gap=None
            else:
                raise RuntimeError(alternative.message)
            exclusions.append(dict(feature=int(fid),extra_bits=gap))
    return dict(feasible=True,ids=selected.tolist(),heads=heads,exclusions=exclusions,
                dictionary_bits=capacity.bit_length()+int(keep[:n].sum())*dict_id_bits,
                training_head_bits=int(costs[n:]@keep[n:]),optimality_gap=float(sol.mip_gap))


def _evaluate_logic_head(phi, head):
    ids, gate, neg_out, neg_in = head
    terms=phi[:,list(ids)]^np.array(neg_in,dtype=bool)
    val=terms.any(1) if gate=='or' else np.logical_xor.reduce(terms,axis=1)
    return val^bool(neg_out)


def _blind_logic_benchmark_case(family, seed, diversity):
    """Training receives just raw measurements and binary compound-task decisions."""
    rng=np.random.default_rng(seed)
    bits=((np.arange(256)[:,None] >> np.arange(8)) & 1).astype(bool)
    observed=bits.copy()
    if family=='mixed_inputs_DNF':
        # Every operation is an invertible GF(2) row operation on the input variables.
        mix_rng=np.random.default_rng(seed+67673)
        for _ in range(48):
            i,j=mix_rng.choice(8,size=2,replace=False)
            observed[:,i]^=observed[:,j]
    catalogue, phi=_blind_lut_catalogue(observed)
    allpairs=list(combinations(range(8),2))
    for _ in range(100):
        axes=[]; primitive=[]
        for idx in rng.choice(len(allpairs),5,replace=False):
            i,j=allpairs[idx]
            neg = rng.integers(2,size=2).astype(bool)
            a, b = (bits[:,i]^neg[0]), (bits[:,j]^neg[1])
            if family=='CNF': atom=a|b
            elif family=='XOR': atom=a^b
            else: atom=a&b
            primitive.append((int(i),int(j),neg.tolist()))
            axes.append(atom)
        atoms=np.column_stack(axes)
        patterns=list(combinations(range(5),2))+list(combinations(range(5),3))
        sub=[];labels=[]
        for ids in patterns:
            v=atoms[:,list(ids)]
            y=v.all(1) if family=='CNF' else (np.logical_xor.reduce(v,axis=1) if family=='XOR' else v.any(1))
            if not y.any() or y.all() or any(np.array_equal(y,z) or np.array_equal(y,~z) for z in [*atoms.T,*labels]):
                continue
            sub.append(ids);labels.append(y)
        if len(labels)>=16:break
    else:raise RuntimeError('Could not generate a nondegenerate bank.')
    perm=rng.permutation(len(labels))
    train_tasks=perm[:12] if diversity=='many' else perm[:1]
    # The same new tasks in the low- and high-diversity arms.
    fresh_tasks=perm[12:]
    train,cal,test=np.split(rng.permutation(256),[128,192])
    Y=np.column_stack(labels)
    model=_fit_blind_logic(observed[train],Y[np.ix_(train,train_tasks)],seed)
    record=dict(family=family,seed=seed,diversity=diversity,training_tasks=len(train_tasks),
                fresh_tasks=len(fresh_tasks),raw_primitives=primitive,training_supports=[sub[i] for i in train_tasks],
                test_supports=[sub[i] for i in fresh_tasks],**model)
    if not model['feasible']:return record
    selected=model['ids']
    pred=np.column_stack([_evaluate_logic_head(phi,head) for head in model['heads']])
    assert np.array_equal(pred[train],Y[np.ix_(train,train_tasks)])
    record['old_task_test_agreement']=float(np.mean(pred[test]==Y[np.ix_(test,train_tasks)]))
    # Ground truth first enters scoring here, after the fitted dictionary is frozen.
    forced=[q['feature'] for q in model['exclusions'] if q['extra_bits'] is None or q['extra_bits']>0]
    record['forced_atom_count']=len(forced)
    record['forced_target_recall']=float(np.mean([
        any(np.array_equal(a,b) or np.array_equal(~a,b) for b in phi[:,forced].T) for a in atoms.T]))
    # Code the truth-restricted dictionary in the same slot and feature language.
    truth_heads=_blind_logic_programs(atoms[train],Y[np.ix_(train,train_tasks)])
    oracle=[]
    for count in range(1,atoms.shape[1]+1):
        for subgroup in combinations(range(atoms.shape[1]),count):
            sizes=[min((len(h[0]) for h in opts if set(h[0]).issubset(subgroup)), default=99) for opts in truth_heads]
            if 99 not in sizes:
                oracle.append(5+8*count+sum(4+5*k for k in sizes))
    record['target_dictionary_bits']=int(min(oracle)) if oracle else None
    record['tried_budget']=model['dictionary_bits']+model['training_head_bits']
    if family!='mixed_inputs_DNF':
        assert record['target_dictionary_bits']>=record['tried_budget']
    rand=rng.choice(phi.shape[1],size=len(selected),replace=False)
    for tag,ids in [('trained',selected),('random',rand)]:
        z=phi[:,ids]
        hits=[any(np.array_equal(a,b) or np.array_equal(~a,b) for b in z.T) for a in atoms.T]
        record[tag+'_recall']=float(np.mean(hits))
        tasks=_blind_logic_programs(z[cal],Y[np.ix_(cal,fresh_tasks)])
        perfect=[];headbits=[]
        for j,opts in zip(fresh_tasks,tasks):
            if opts:
                best=opts[0]
                good=np.array_equal(_evaluate_logic_head(z[test],best),Y[test,j])
                perfect.append(good)
                if good:headbits.append(4+5*len(best[0]))
            else: perfect.append(False)
        record[tag+'_new_perfect']=float(np.mean(perfect))
        record[tag+'_new_passing_bits']=float(np.mean(headbits)) if headbits else None
    return record


def run_blind_logic_study(seeds=(171,282,393,504,615,726,837,948)):
    return [_blind_logic_benchmark_case(family,seed,diversity)
            for family in ('DNF','CNF','XOR','mixed_inputs_DNF') for seed in seeds
            for diversity in ('one','many')]

# %% Dictionary learning on mixed Boolean activations
"""Blinded amortized dictionary learning on Boolean teacher groups.

These functions extend the controlled Boolean experiments. Dictionary training sees
sensor activations and the outputs of training tasks only. Labels for individual
coordinates are available solely in the post-freeze evaluation below.
"""
from functools import lru_cache
from itertools import combinations
import numpy as np


def _blind_unit_columns(array):
    return array / np.maximum(np.linalg.norm(array, axis=0), 1e-14)


def _blind_jacobi(directions, initial, tau=None, sweeps=18):
    """Orthogonal coordinate descent on L1 or log(1 + |coefficient| / tau).

    Within each interval where component signs are fixed the group objective
    is concave in the rotation angle. Therefore a pairwise minimum occurs
    at an angle that zeroes one observed coefficient. Norms cannot shrink.
    """
    basis = initial.copy()
    code = directions @ basis
    for _ in range(sweeps):
        total_gain = 0.
        for i, j in combinations(range(basis.shape[1]), 2):
            a, b = code[:, i], code[:, j]
            angles = np.r_[0., np.mod(np.arctan2(b, a), np.pi/2)]
            co, si = np.cos(angles), np.sin(angles)
            left = np.abs(a[:, None] * co + b[:, None] * si)
            right = np.abs(b[:, None] * co - a[:, None] * si)
            cost = (left + right if tau is None else
                    np.log1p(left/tau) + np.log1p(right/tau)).sum(0)
            best = np.argmin(cost)
            gain = cost[0] - cost[best]
            if gain < 1e-11:
                continue
            rotation = np.array([[co[best], -si[best]], [si[best], co[best]]])
            code[:, [i,j]] = code[:, [i,j]] @ rotation
            basis[:, [i,j]] = basis[:, [i,j]] @ rotation
            total_gain += gain
        if total_gain < 1e-8:
            break
    score = np.abs(code).sum() if tau is None else np.log1p(np.abs(code)/tau).sum()
    return float(score), basis


def _blind_oblique_fit(directions, initial):
    """Learn a unit-column, invertible basis allowing oblique axes via smooth continuation."""
    from scipy.optimize import minimize
    dim=initial.shape[0]
    weights=directions.T
    basis=initial.copy()
    for smoothing,tau in ((.035,None),(.012,.07),(.002,.035),(.00015,.025)):
        def loss(flat):
            raw=flat.reshape(dim,dim)
            norm=np.maximum(np.linalg.norm(raw,axis=0),1e-12)
            transform=raw/norm
            sign,logdet=np.linalg.slogdet(transform)
            if sign==0 or logdet < -16:
                return 1e8+np.sum(flat**2),2*flat
            coeff=np.linalg.solve(transform,weights)
            absolute=np.sqrt(coeff**2+smoothing**2)
            if tau is None:
                penalty=absolute
                derivative=coeff/absolute
            else:
                penalty=np.log1p(absolute/tau)
                derivative=(coeff/absolute)/(tau+absolute)
            # Small log-volume barrier discourages nearly redundant axes.
            barrier=.004
            objective=np.sum(penalty)/weights.shape[1]-barrier*logdet
            grad=np.linalg.solve(transform.T,-derivative@coeff.T/weights.shape[1]-barrier*np.eye(dim))
            tangent=(grad-transform*(grad*transform).sum(0))/norm
            return objective,tangent.ravel()
        result=minimize(loss,basis.ravel(),jac=True,method='L-BFGS-B',
                        options=dict(maxiter=180,ftol=1e-11,gtol=2e-7,maxls=30))
        basis=_blind_unit_columns(result.x.reshape(dim,dim))
    return basis


def fit_blind_task_basis(sensor, responses, seed, *, binary=False, restarts=4):
    """Fit equivalent full-width dictionaries. Inputs are measured training rows only."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    centered = sensor - sensor.mean(0)
    if binary:
        heads = []
        for labels in responses.T:
            if np.unique(labels).size < 2:
                continue
            model = LogisticRegression(C=10., solver='lbfgs', max_iter=600).fit(sensor,labels)
            heads.append(model.coef_[0])
        coef = np.asarray(heads)
    else:
        coef = np.linalg.lstsq(centered, responses-responses.mean(0),rcond=None)[0].T
    coef = _blind_unit_columns(coef.T).T
    _,_,right = np.linalg.svd(coef,full_matrices=True)
    pca, ica, _, converged = _bc_unsupervised_basis(sensor,np.arange(len(sensor)),rng)
    starts = [right.T, np.eye(sensor.shape[1])]
    for _ in range(max(0,restarts-2)):
        starts.append(_bc_rotation(sensor.shape[1],rng))
    l1 = [_blind_jacobi(coef,q) for q in starts]
    _, smooth = min(l1,key=lambda pair:pair[0])
    logfits = [_blind_jacobi(coef,q,tau=.025) for _,q in l1]
    _, logfit = min(logfits,key=lambda pair:pair[0])
    fitted = dict(sensor=np.eye(sensor.shape[1]), activation_pca=pca,
                  activation_ica=ica, task_svd=right.T, task_l1=smooth, task_log=logfit,
                  task_oblique=_blind_oblique_fit(coef,logfit))
    # Fixed precision, shared unit-norm convention. Score these decoded bases.
    fitted = {k:_blind_unit_columns(v).astype(np.float32).astype(float) for k,v in fitted.items()}
    return fitted, dict(ica_converged=converged,training_tasks=coef.shape[0],
                        l1_objectives=[float(s) for s,_ in l1],
                        log_objectives=[float(s) for s,_ in logfits])


def _blind_task_problem(family, seed, regime):
    rng=np.random.default_rng(seed)
    _, atoms, terms = _bc_clause_inputs('DNF' if family=='dense_null' else family,rng)
    width=atoms.shape[1]
    rotation=_bc_rotation(width,rng)
    if regime=='oblique':
        # Unknown nonorthogonal sensor mixing, condition number exactly four.
        rotation=rotation@np.diag(np.geomspace(.5,2.,width))@_bc_rotation(width,np.random.default_rng(seed+179))
    sensor=atoms@rotation
    order=rng.permutation(len(atoms)); train,valid,test=np.split(order,[128,192])
    scope=[ids for k in (2,3) for ids in combinations(range(width),k)]
    perm=rng.permutation(len(scope))
    weights=np.zeros((len(scope),width))
    for i,j in enumerate(perm):
        weights[i,list(scope[j])]=1
    if family=='dense_null':
        weights=rng.normal(size=weights.shape)
    y=atoms@weights.T
    if family=='DNF':
        y-=.5
    elif family=='CNF':
        y+=.5-weights.sum(1)
    elif family=='parity_vote':
        y-=(weights.sum(1)//2)+.5
    else:
        for j in range(y.shape[1]):
            unique=np.unique(y[train,j])
            mid=(unique[1:]+unique[:-1])/2
            y[:,j]-=mid[np.argmin(abs(mid-np.median(y[train,j])))]
    if regime=='binary':
        # Distinct supports can implement the same Boolean function through
        # logical absorption. The data generator removes those coincidences
        # before handing any task decisions to the trainer. It also excludes
        # accidental single-clause or complemented-single-clause answers.
        forbidden={col.tobytes() for col in np.r_[atoms.T==1,atoms.T==0]}
        extra=list(combinations(range(width),4))
        rnd=np.random.default_rng(seed+920)
        remaining=iter(rnd.permutation(len(extra)))
        for j in range(y.shape[1]):
            while True:
                outcomes=y[:,j]>1e-10
                key=outcomes.tobytes()
                if key not in forbidden and all(np.ptp(outcomes[ids].astype(int)) for ids in (train,valid,test)):
                    forbidden.update((key,(~outcomes).tobytes()))
                    break
                try:
                    support=extra[next(remaining)]
                except StopIteration:
                    raise RuntimeError('Not enough distinct, nontrivial compound tasks.')
                y[:,j]=atoms[:,support].sum(1)+(-.5 if family=='DNF' else .5-len(support))
    # Always hold out the exact same 24 test tasks from all three procedures.
    train_tasks=np.arange(48)
    if regime=='few_tasks':
        train_tasks=train_tasks[:4]
    valid_tasks=np.arange(48,60)
    test_tasks=np.arange(60,84)
    return sensor,atoms,terms,y,(train,valid,test),(train_tasks,valid_tasks,test_tasks)


@lru_cache(maxsize=12)
def _blind_subsets(width, k):
    return np.asarray(list(combinations(range(width),k)),dtype=int)


def _blind_score_heads(z, targets, ids, decision_labels=None):
    """Fit new heads after freezing D; choose one candidate per task on validation only.

    Each raw32 intercept and nonzero weight is charged. A 2-bit row header selects
    bias-only, raw32, tied magnitude, or symmetric quantized weights; optional
    precision uses 2 bits, signed packed coefficients use b bits (3,5,8,12).
    Subset size and its lexicographic rank are charged. Select the training-best
    subset per cardinality, offer encodings of that subset and a full float64
    fallback distinguished by an outer bit. All candidate messages are decodable.
    """
    from math import comb
    tr,va,te=ids
    n,d=z.shape
    m=targets.shape[1]
    xcenter=z[tr].mean(0)
    ycenter=targets[tr].mean(0)
    x=z[tr]-xcenter
    t=targets[tr]-ycenter
    gram=x.T@x
    cross=x.T@t
    scale=np.maximum(targets[tr].std(0),1e-10)
    rows=np.arange(m)
    errors=[]; mismatches=[]; costs=[]; sizes=[]
    labels=(targets>1e-10) if decision_labels is None else decision_labels
    def offer(weights, intercept, bits,k):
        yy=z@weights+intercept
        vv=np.sqrt(((yy[va]-targets[va])**2).mean(0))/scale
        tt=np.sqrt(((yy[te]-targets[te])**2).mean(0))/scale
        dv=np.mean((yy[va]>1e-10)!=labels[va],0)
        dt=np.mean((yy[te]>1e-10)!=labels[te],0)
        errors.append((vv,tt));mismatches.append((dv,dt))
        costs.append(np.broadcast_to(bits,(m,)))
        sizes.append(np.broadcast_to(k,(m,)))
    offer(np.zeros((d,m)),ycenter.astype(np.float32),35,0)
    for k in range(1,d+1):
        S=_blind_subsets(d,k)
        gg=gram[S[:,:,None],S[:,None,:]]
        cc=cross[S]
        # One solve per support; singular fixtures can occur in numerical controls.
        beta=np.linalg.pinv(gg,hermitian=True,rcond=1e-12)@cc
        best=np.argmax((beta*cc).sum(axis=1),axis=0)
        full=np.zeros((d,m))
        full[S[best],rows[:,None]]=beta[best,:,rows]
        bias=(ycenter-xcenter@full).astype(np.float32).astype(float)
        header=35+(d).bit_length()+(comb(d,k)-1).bit_length()
        offer(full.astype(np.float32),bias,header+32*k,k)
        mean=(np.abs(full).sum(0)/k).astype(np.float32)
        offer(np.sign(full)*mean,bias,header+32+k,k)
        maximum=np.abs(full).max(0).astype(np.float32).astype(float)
        for precision in (3,5,8,12):
            steps=np.where(maximum>0,maximum,1)/(2**(precision-1)-1)
            rounded=np.rint(full/steps)
            nz=np.count_nonzero(rounded,axis=0)
            bits=[35+d.bit_length()+(comb(d,int(s))-1).bit_length()+34+precision*s for s in nz]
            offer(rounded*steps,bias,np.asarray(bits),nz)
    # Full raw64 is an available fallback for exactly affine targets.
    dense=np.linalg.lstsq(x,t,rcond=None)[0]
    offer(dense,ycenter-xcenter@dense,1+64*(d+1),d)
    err=np.asarray(errors); dis=np.asarray(mismatches)
    costs=np.asarray(costs); sizes=np.asarray(sizes)
    if decision_labels is not None:
        # In binary-only validation, all soft scores came from classifiers trained
        # exclusively on observed decisions. No preactivation fidelity is requested.
        eligible=dis[:,0,:]==0
        best=np.min(np.where(eligible,costs,np.inf),axis=0)
        ok=np.isfinite(best)
        return best
    eligible=(err[:,0,:]<=.075+1e-12)&(dis[:,0,:]==0.)
    if not eligible.any(0).all():
        raise ValueError('Dense affine fallback did not match the validation task.')
    # Smaller validation error breaks equal cost ties.
    picked=np.argmin(np.where(eligible,costs+1e-5*err[:,0,:],np.inf),axis=0)
    parents=np.argmin(np.where(eligible,sizes+1e-5*err[:,0,:],np.inf),axis=0)
    def point(index):
        return dict(bits=costs[index,rows].astype(int).tolist(),
                    parents=sizes[index,rows].astype(int).tolist(),
                    nrmse=err[index,1,rows].tolist(),disagreement=dis[index,1,rows].tolist(),
                    validation_nrmse=err[index,0,rows].tolist(),
                    pass_test=((err[index,1,rows]<=.1+1e-12)&(dis[index,1,rows]==0)).tolist())
    return dict(rate=point(picked),parents=point(parents))


def _blind_threshold_rate(z, labels, fit, valid, test=None):
    """Fit sparse signed sums and thresholds to decisions only, then validate.

    Class predictions are invariant to positive rescaling, so a signed unit sum
    and one float32 threshold is a complete decodable readout. Exhaust all
    supports through size 4, including every sign pattern, for an affordable
    shared alternative to encoding an estimated logistic-regression score.
    """
    from math import comb
    from itertools import product
    d=z.shape[1]
    best=np.full(labels.shape[1],np.inf)
    test_errors=np.full(labels.shape[1],-1)
    for j in range(labels.shape[1]):
        if np.unique(labels[fit,j]).size==1 and np.all(labels[valid,j]==labels[fit[0],j]):
            best[j]=2.  # one bit for the constant and one format bit
            if test is not None:
                test_errors[j]=np.sum(labels[test,j]!=labels[fit[0],j])
    for k in range(1,min(d,4)+1):
        support=_blind_subsets(d,k)
        signs=np.asarray(list(product((-1,1),repeat=k)))
        vectors=np.zeros((len(support),len(signs),d))
        for i,S in enumerate(support):
            vectors[i][:,S]=signs
        projection=z@vectors.reshape(-1,d).T
        # Format flag + k + support rank + one sign per parent + threshold.
        bits=1+d.bit_length()+(comb(d,k)-1).bit_length()+k+32
        for j,y in enumerate(labels.T):
            pos=y[fit]
            if np.all(pos) or not np.any(pos) or best[j]<=bits:
                continue
            hi=projection[fit[pos]].min(0);lo=projection[fit[~pos]].max(0)
            threshold=((hi+lo)/2).astype(np.float32)
            safe=(hi>threshold)&(lo<=threshold)
            if np.any(safe):
                pred=projection[valid][:,safe]>threshold[safe]
                good=np.flatnonzero(safe)[np.all(pred==y[valid,None],axis=0)]
                if len(good):
                    best[j]=bits
                    if test is not None:
                        # Break ties at fixed k by training margin only.
                        i=good[np.argmax((hi-lo)[good])]
                        test_errors[j]=np.sum((projection[test,i]>threshold[i])!=y[test])
    if test is None:
        return best
    return dict(bits=[int(b) if np.isfinite(b) else None for b in best],
                test_errors=[int(e) if e>=0 else None for e in test_errors])


def _blind_selection_decisions(x, labels, fitrows):
    """Produce proposals from binary training decisions for the new selection tasks."""
    from sklearn.linear_model import LogisticRegression
    soft=[]
    for target in labels.T:
        if len(np.unique(target[fitrows]))==1:
            soft.append(np.full(len(x),1. if target[fitrows][0] else -1.))
        else:
            model=LogisticRegression(C=1000.,solver='lbfgs',max_iter=1500)
            model.fit(x[fitrows],target[fitrows])
            soft.append(model.decision_function(x))
    return np.column_stack(soft)


def _blind_concept_audit(z, truth, fit, test):
    """Post-freeze semantic evaluation only: one-to-one matching and calibrated thresholds."""
    from scipy.optimize import linear_sum_assignment
    def corr(rows):
        return (_blind_unit_columns(z[rows]-z[rows].mean(0)).T
                @ _blind_unit_columns(truth[rows]-truth[rows].mean(0)))
    train_corr=corr(fit)
    ge,concept=linear_sum_assignment(-np.abs(train_corr))
    oriented=np.sign(train_corr[ge,concept])
    signed=corr(test)[ge,concept]*oriented
    matches=[]
    for g,t,orientation,r in zip(ge,concept,oriented,signed):
        v=z[:,g]*orientation
        values=np.unique(v[fit])
        boundaries=(values[1:]+values[:-1])/2
        chosen=np.argmax(((v[fit,None]>boundaries)==truth[fit,t,None]).mean(0))
        threshold=boundaries[chosen]
        prediction=v[test]>threshold
        matches.append(dict(feature=int(g),concept=int(t),sign=int(orientation),threshold=float(threshold),
                            correlation=float(r),exact_on_test=bool(np.array_equal(prediction,truth[test,t])),
                            classification_errors=int(np.sum(prediction!=truth[test,t]))))
    return dict(alignment=float(np.clip(signed.mean(),-1,1)),matches=matches,
                exact_test_features=sum(m['exact_on_test'] for m in matches))


def run_blind_boolean_learning(repeats=8, seed=73091):
    """Training-only smooth sparsity proposals; amortized-bit model selection.

    Conditions hold teacher, sensor and target partitions fixed within each regime
    except for the explicit oblique mixing stress. Four family × base conditions,
    plus reduced diversity, labels-only and oblique sensors on both logic families.
    """
    records=[]
    families=['DNF','CNF','parity_vote','dense_null']
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        for f,family in enumerate(families):
            regimes=['analog','few_tasks','binary','oblique'] if family in ('DNF','CNF') else ['analog']
            for r in range(repeats):
                problem_seed=seed+f*10093+r*31
                for regime in regimes:
                    sensor,atoms,terms,y,ids,taskids=_blind_task_problem(family,problem_seed,regime)
                    tr,va,te=ids
                    fit,select,assess=taskids
                    responses=y[tr][:,fit]
                    if regime=='binary':
                        responses=responses>1e-10
                    bases,optim=fit_blind_task_basis(sensor[tr],responses,problem_seed+731,
                                                     binary=regime=='binary')
                    # Select the dictionary with new validation-task labels exclusively on
                    # training and validation assignments. The test rows are inaccessible here.
                    selections={};proxy_selection={};variants={}
                    fitval=np.r_[tr,va]
                    select_ids=(np.arange(len(tr)),np.arange(len(tr),len(fitval)),np.arange(len(tr),len(fitval)))
                    if regime=='binary':
                        observed_labels=y[fitval][:,select]>1e-10
                        val_soft=_blind_selection_decisions(sensor[fitval],observed_labels,select_ids[0])
                    for name,basis in bases.items():
                        z=sensor@basis
                        if regime=='binary':
                            proxy=_blind_score_heads(z[fitval],val_soft,select_ids,observed_labels)
                            visible=np.isfinite(proxy)
                            proxy_selection[name]=(int((~visible).sum()),float(proxy[visible].mean()) if visible.any() else 0.)
                            direct=_blind_threshold_rate(z[fitval],observed_labels,select_ids[0],select_ids[1])
                            # One bit identifies the direct versus the proxy-trained format.
                            combined=np.minimum(proxy,direct)+1
                            visible=np.isfinite(combined)
                            missing=int((~visible).sum())
                            mean_bits=float(combined[visible].mean()) if visible.any() else 0.
                        else:
                            val_heads=_blind_score_heads(z[fitval],y[fitval][:,select],select_ids)['rate']
                            mean_bits,missing=float(np.mean(val_heads['bits'])),0
                        dictbits=1 if name=='sensor' else 1+32*basis.size
                        selections[name]=dict(dictionary_bits=dictbits,
                                              validation_readout_bits=mean_bits,missing_validation_heads=missing)
                    selected={};proxy_selected={}
                    for horizon in (8,32,128,512):
                        chosen=min(selections,key=lambda m:(selections[m]['missing_validation_heads'],
                                   selections[m]['validation_readout_bits']+
                                   selections[m]['dictionary_bits']/horizon))
                        selected[str(horizon)]=chosen
                        if proxy_selection:
                            proxy_selected[str(horizon)]=min(selections,key=lambda m:(proxy_selection[m][0],
                                      proxy_selection[m][1]+selections[m]['dictionary_bits']/horizon))
                    # Dictionary selection is complete before probing any planted coordinate or test task.
                    for name,basis in bases.items():
                        z=sensor@basis
                        test_heads=_blind_score_heads(z,y[:,assess],ids)
                        variants[name]=dict(**_blind_concept_audit(z,atoms,tr,te),basis=basis.tolist(),
                                            rate=test_heads['rate'],parents=test_heads['parents'])
                        if regime=='binary':
                            variants[name]['direct_binary_transfer']=_blind_threshold_rate(
                                z,y[:,assess]>1e-10,tr,va,te)
                    records.append(dict(family=family,regime=regime,repeat=r,seed=problem_seed,
                                        n_fit=len(fit),n_selection=len(select),n_test=len(assess),
                                        input_partition=[a.tolist() for a in ids],truth_terms_for_scoring=terms,optimization=optim,
                                        selection=selections,selected=selected,proxy_binary_selected=proxy_selected,variants=variants))
    return dict(records=records,settings=dict(seed=seed,repeats=repeats,dimension=8,
                train_inputs=128,validation_inputs=64,test_inputs=64,
                validation_rmse=.075,test_rmse=.10,allowed_decision_disagreements=0,
                default_deployment_tasks=128))

# %% Continuous factors and real-data transfer
"""Blind rotation and dictionary learning for continuous multi-task readouts."""
import numpy as np


def _cont_haar(width, rng):
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    return q * np.where(np.diag(r) < 0, -1., 1.)


def _cont_identification(codes, attributes, calibration, test):
    """Fit a signed one-to-one assignment on calibration rows, score only on test."""
    from scipy.optimize import linear_sum_assignment

    def cross(a, b, rows):
        a = a[rows] - a[rows].mean(0)
        b = b[rows] - b[rows].mean(0)
        a /= np.maximum(np.linalg.norm(a, axis=0), 1e-12)
        b /= np.maximum(np.linalg.norm(b, axis=0), 1e-12)
        return a.T @ b

    correlations = cross(codes, attributes, calibration)
    i, j = linear_sum_assignment(-np.abs(correlations))
    test_scores = np.sign(correlations[i, j]) * cross(codes, attributes, test)[i, j]
    return float(test_scores.mean()), test_scores[np.argsort(j)].tolist()


def _cont_weight_dictionary(inputs, donor_outputs, seed, threshold=.12, starts=6):
    """Learner API. Only observed training rows and multi-task outputs enter here.

    A row of W is an OLS head on observed inputs, normalized to unit length.
    Optimize ||W-A B.T||² + threshold² * nnz(A) with unit-length dictionary
    columns B. Orthogonal B uses hard threshold/Procrustes updates; oblique B
    uses coordinate descent and penalized least squares, with a conditioning cap.
    No ground-truth attributes, new tasks, supports or old teacher weights enter.
    """
    x = inputs - inputs.mean(0)
    y = donor_outputs - donor_outputs.mean(0)
    raw = np.linalg.lstsq(x, y, rcond=None)[0].T
    weights = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    d = x.shape[1]
    rng = np.random.default_rng(seed)
    u, _, _ = np.linalg.svd(weights.T, full_matrices=True)
    task_pca = u
    penalty = threshold**2

    def score(a, b):
        return float(((weights-a @ b.T)**2).sum() + penalty * np.count_nonzero(a))

    def sparse_rotation(target, initial):
        best = None
        init = [np.eye(d), initial] + [_cont_haar(d, rng) for _ in range(starts-2)]
        for b in init:
            for iteration in range(100):
                # Continuation avoids the dense fixed point at small thresholds.
                cutoff = max(threshold, .43 * .946**iteration)
                a = target @ b
                a[np.abs(a) <= cutoff] = 0.
                left, _, right = np.linalg.svd(target.T @ a, full_matrices=False)
                new = left @ right
                change = np.max(abs(new-b))
                b = new
                if cutoff == threshold and change < 1e-7:
                    break
            a = target @ b
            a[np.abs(a) <= threshold] = 0.
            val = float(np.sum((target-a @ b.T)**2) + penalty*np.count_nonzero(a))
            if best is None or val < best[0]:
                best = val,b,a
        return best

    orth_cost, orth, ac = sparse_rotation(weights,u)
    oblique, a = orth.copy(), ac.copy()

    def refine(atoms, coef):
        residual = weights - coef @ atoms.T
        for _ in range(15):
            old = coef.copy()
            for j in range(d):
                residual += coef[:, j:j+1] * atoms[None,:,j]
                proposed = residual @ atoms[:,j]
                coef[:,j] = np.where(abs(proposed)>threshold, proposed, 0.)
                residual -= coef[:, j:j+1] * atoms[None,:,j]
            if np.max(np.abs(coef-old)) < 1e-7:
                break
        return coef

    # Full-rank dictionaries only; a rank-deficient donor bank gives no
    # information about an unconstrained complement, so keep it orthogonal.
    if len(weights) >= 2*d and np.linalg.matrix_rank(weights)==d:
        # Whitening task coefficients, rather than inputs, supplies a second
        # initialization for oblique factors. Candidate choice uses donor loss only.
        eig, u = np.linalg.eigh(raw.T @ raw / len(raw))
        scale = np.sqrt(np.maximum(eig, 1e-6 * eig.max()))
        white = (raw @ u) / scale
        white /= np.maximum(np.linalg.norm(white,axis=1,keepdims=True),1e-12)
        _, rotation, _ = sparse_rotation(white,np.eye(d))
        initial = (u*scale) @ rotation
        initial /= np.linalg.norm(initial,axis=0)
        candidates = [(orth.copy(), ac.copy())]
        if np.linalg.cond(initial) < 35:
            candidates.append((initial, np.linalg.solve(initial, weights.T).T))
        best = (orth_cost,orth.copy(),ac.copy())
        for atoms, coefficients in candidates:
            for _ in range(100):
                coefficients = refine(atoms,coefficients)
                incumbent = score(coefficients,atoms)
                if incumbent < best[0]:
                    best = incumbent,atoms.copy(),coefficients.copy()
                identity = np.eye(d)*1e-6
                candidate = np.linalg.solve(coefficients.T@coefficients + identity,
                    coefficients.T@weights + identity@atoms.T).T
                lengths = np.linalg.norm(candidate,axis=0)
                if lengths.min()<1e-8 or np.linalg.cond(candidate)>35:
                    break
                candidate /= lengths
                new_a = coefficients*lengths
                updated = score(new_a,candidate)
                if updated > incumbent+1e-9:
                    break
                atoms,coefficients = candidate,new_a
                if updated < best[0]:
                    best = updated,atoms.copy(),coefficients.copy()
                if incumbent-updated < 1e-9:
                    break
        _, oblique, a = best
    oblique_cost = score(a,oblique)
    assert oblique_cost <= orth_cost + 1e-7
    raw_cost = np.minimum(weights**2,penalty).sum()
    return dict(task_pca=task_pca, sparse_orth=orth, sparse_oblique=oblique), dict(
        identity_proxy=float(raw_cost / len(weights)), orth_proxy=float(orth_cost / len(weights)),
        oblique_proxy=float(oblique_cost / len(weights)),
        oblique_condition=float(np.linalg.cond(oblique)), donor_heads=len(weights),
        raw_donor_rank=int(np.linalg.matrix_rank(weights)), threshold=threshold)


def _cont_input_bases(xfit, seed):
    from sklearn.decomposition import FastICA
    from sklearn.exceptions import ConvergenceWarning
    import warnings
    xc = xfit-xfit.mean(0)
    _, _, pca = np.linalg.svd(xc,full_matrices=False)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter('always', ConvergenceWarning)
        ica = FastICA(random_state=seed, max_iter=1200, tol=.001,
                      whiten='unit-variance').fit(xc)
    return {'observed':np.eye(xfit.shape[1]),'pca':pca.T,'ica':ica.components_.T}, not any(
        issubclass(w.category,ConvergenceWarning) for w in ws)


def _cont_score_heads(x, y, basis, split, reference=False, decision_check=False):
    """Independent heads fit on train; choose actual finite raw32 messages on validation.

    A message consists of a support-size header, subset rank, float32 weights and
    a float32 intercept plus 2 format bits. Decoder uses the known basis. The
    complete quantized map is evaluated separately on the unseen test rows.
    """
    import math
    tr, va, te = split
    b = np.asarray(basis,dtype=np.float32).astype(float)
    if np.linalg.cond(b) > 1e6:
        raise ValueError('Numerically singular feature dictionary')
    z = x@b
    d = z.shape[1]
    # Score on physical z units without assuming empirical normalization at decode.
    zmean = z[tr].mean(0)
    ymean = y[tr].mean(0)
    sd = np.maximum(y[tr].std(0),1e-12)
    path,_ = _best_fixed_width_readouts(z[tr]-zmean,y[tr]-ymean)
    weights = path.astype(np.float32).astype(float)
    intercept = (ymean - np.einsum('d,kdt->kt',zmean,path)).astype(np.float32).astype(float)
    pred = np.einsum('nd,kdt->knt',z,weights) + intercept[:,None,:]
    errs = ((pred-y)/sd)**2
    rmse = np.sqrt(errs[:,va].mean(1))
    test = np.sqrt(errs[:,te].mean(1))
    choose = (rmse<=.070).argmax(0)
    rows = np.arange(y.shape[1])
    if not np.all(rmse[choose,rows]<=.070):
        raise ValueError('Full affine readout failed the validation budget.')
    rates = [2+(d+1-1).bit_length()+32+32*int(k)+(math.comb(d,int(k))-1).bit_length() for k in choose]
    ds = 1 if reference else (1+32*d*d)
    passing = test[choose,rows]<=.100
    result = dict(parents=choose.tolist(),bits=rates,test_rmse=test[choose,rows].tolist(),
                test_pass=passing.tolist(), dictionary_bits=ds,
                task_rate=float(np.mean(rates)), test_passes=int(sum(passing)),n_heads=len(rows),
                two_parent_nrmse=float(np.sqrt(np.mean(test[2]**2))),
                dense_worst_nrmse=float(test[-1].max()))
    if decision_check:
        flips=(pred>=0)!=(y[None,:,:]>=0)
        eligible=(rmse<=.070)&(~np.any(flips[:,va,:],axis=1))
        choice=np.argmax(eligible,axis=0)
        if not np.all(eligible[choice,rows]):
            raise AssertionError('No decision-preserving validation message for a class head')
        heldout_ok=(test[choice,rows]<=.10)&(~np.any(flips[:,te,:],axis=1)[choice,rows])
        result['strict_sign']=dict(parents=choice.tolist(),test_pass=heldout_ok.tolist(),
            bits=[2+d.bit_length()+32+32*int(k)+(math.comb(d,int(k))-1).bit_length() for k in choice])
    return result


def _cont_synthetic(seed, regime):
    from itertools import combinations
    rng = np.random.default_rng(seed)
    d=8
    n=1500
    factors=rng.normal(size=(n,d))
    if regime=='correlated_sparse':
        factors = np.sqrt(.45)*factors+np.sqrt(.55)*rng.normal(size=(n,1))
    observations=_cont_haar(d,rng)
    if regime=='oblique_sparse':
        observations = _cont_haar(d,rng)@np.diag(np.geomspace(.47,2.2,d))@observations
    x=factors@observations
    split=tuple(np.array_split(rng.permutation(n),[750,1100]))
    pairs=list(combinations(range(d),2))
    rng.shuffle(pairs)
    if regime in ('locked_pair','locked_triple'):
        # All sparse computations see one equal-weight sum of two or three factors.
        # Mixes including only one of these factors never appear.
        pairs=list(combinations(range(7 if regime=='locked_pair' else 6),2))
        rng.shuffle(pairs)
    m=len(pairs)*2//3
    def tasks(supports,repeat):
        weights=[]
        for a,b in supports:
            for _ in range(repeat):
                v=np.zeros(7 if regime=='locked_pair' else 6 if regime=='locked_triple' else d)
                v[[a,b]]=rng.uniform(.55,1.45,size=2)*rng.choice([-1,1],size=2)
                if regime=='locked_pair':
                    v=np.r_[v[0]/np.sqrt(2),v[0]/np.sqrt(2),v[1:]]
                elif regime=='locked_triple':
                    v=np.r_[np.repeat(v[0]/np.sqrt(3),3),v[1:]]
                if regime=='isotropic_tasks':
                    v=rng.normal(size=d)
                weights.append(v / np.linalg.norm(v))
        return np.asarray(weights).T
    source=factors@tasks(pairs[:m],6)
    target=factors@tasks(pairs[m:],3)
    # The only supervised signal exposed to the optimizer is the multi-output
    # observed target matrix, with independent 2%-SD measurement noise.
    source+=.02*source.std(0)*rng.normal(size=source.shape)
    unrelated=factors@rng.normal(size=(d,18))
    return x,source,dict(new_related=target,new_dense=unrelated),factors,split


def run_blind_continuous_study(seeds=(1213,1601,2119,3019,4093,5501)):
    """Learn blind dictionaries with a sparsity-cost surrogate; audit transfer and alignment."""
    from threadpoolctl import threadpool_limits
    from sklearn.datasets import load_digits,load_wine
    experiments=[]
    with threadpool_limits(limits=1):
        def evaluate(name,seed,x,train_y,heads,attr,split,truth_name,extra=None):
            tr,va,te=split
            learned,metrics=_cont_weight_dictionary(x[tr],train_y[tr],seed+79)
            bases,ica_converged=_cont_input_bases(x[tr],seed+305)
            bases.update(learned)
            result={}
            for nm,mat in bases.items():
                mat=mat.astype(np.float32).astype(float)
                score,matched=_cont_identification(x@mat,attr,va,te)
                donor_fit = _cont_score_heads(x,train_y,mat,split,nm=='observed')
                result[nm]=dict(alignment=score,alignment_by_attribute=matched,donor_rate=donor_fit['task_rate'],
                    dictionary_bits=donor_fit['dictionary_bits'],
                    banks={bank:_cont_score_heads(x,y,mat,split,nm=='observed',bank=='new_class_heads') for bank,y in heads.items()})
            # Direct finite model selection at a fixed validation distortion. Only
            # donor rates and dictionary messages enter; external attributes and
            # new task banks are inaccessible. No decoder depends on the task list.
            choices={}
            for horizon in sorted(set([1,6,16,32,128,train_y.shape[1]])):
                costs={m:v['donor_rate']+v['dictionary_bits']/horizon for m,v in result.items()}
                selected=min(costs,key=costs.get)
                choices[str(horizon)]=dict(method=selected,bits_per_donor_plus_share=costs[selected])
            # Reserve entire new supports (three random readouts per support)
            # for model selection, then evaluate its chosen dictionary on other
            # support groups as well as unseen data rows. No semantic score enters.
            crossfit={}
            if 'new_related' in heads:
                task_count = heads['new_related'].shape[1]
                split_task = 3 * max(1, (task_count//3)//3)
                for horizon in (6,16,128,train_y.shape[1]):
                    costs={m:float(np.mean(v['banks']['new_related']['bits'][:split_task]))+
                           v['dictionary_bits']/horizon for m,v in result.items()}
                    selected=min(costs,key=costs.get)
                    future=result[selected]['banks']['new_related']
                    keep=slice(split_task,None)
                    crossfit[str(horizon)]=dict(method=selected,calibration_tasks=split_task,
                        evaluation_tasks=task_count-split_task,
                        evaluation_head_bits=float(np.mean(future['bits'][keep])),
                        evaluation_total_per_task=float(np.mean(future['bits'][keep]))+
                            result[selected]['dictionary_bits']/horizon,
                        evaluation_test_passes=int(sum(future['test_pass'][keep])))
            experiments.append(dict(dataset=name,seed=int(seed),protocol=metrics,ica_converged=ica_converged,
                split_sizes=[int(len(v)) for v in split],attribute_type=truth_name,methods=result,
                details=extra or {},finite_rate_choices=choices,task_crossfit_choices=crossfit))

        for seed in seeds:
            for regime in ('independent_sparse','correlated_sparse','oblique_sparse','isotropic_tasks','locked_pair','locked_triple'):
                x,train_y,heads,attr,spl=_cont_synthetic(seed,regime)
                evaluate(regime,seed,x,train_y,heads,attr,spl,'planted_continuous_factors')
        for case in real_parent_cases(seeds=seeds,n_rotations=0):
            seed=case['seed']
            name=case['dataset']
            x=case['x']
            if name=='wine':
                attr=load_wine().data.astype(float)
                names=list(load_wine().feature_names)
                truth_name='measured_chemical_attributes'
            else:
                data=load_digits().images
                attr=np.column_stack([data[:,r:r+4,c:c+2].sum((1,2))
                                      for r in (0,4) for c in (0,2,4,6)])
                names=[f'pixel_mass_rows_{r}_to_{r+3}_cols_{c}_to_{c+1}'
                       for r in (0,4) for c in (0,2,4,6)]
                truth_name='image_ink_in_eight_regions'
            # Preserve natural inputs as an identity baseline; add a single
            # rotation to all inputs only in planted experiments.
            heads={}
            for bank,w,b,_ in _transfer_target_banks(case):
                if bank!='original':
                    heads[bank]=x@w+b
            evaluate(name,seed,x,case['target'],heads,attr,case['groups'],truth_name,
                     dict(attribute_names=names,mlp_test_accuracy=case['accuracy']))
    return dict(seeds=list(seeds),experiments=experiments,
        note='The dictionary learner sees training inputs and old multi-task outputs only. Synthetic transfer uses unseen pair supports except in the isotropic control, in which independent dense tasks are drawn. Real transfer uses old MLP neurons as source and new frozen class readouts. Only evaluation sees attributes. Finite readout messages use fixed32 coefficients and support rank; basis payload charged once. The sparse fitting loss is an explicit surrogate; held-out costs and failures are reported separately.')

# %% Training dictionaries in the frozen DNF and CNF networks
def _nal_packet_bits(width, count):
    """Fixed row family: float32 intercept, combinatorial support and float32 coefficients."""
    from math import comb
    return 32 + width.bit_length() + (comb(width, count) - 1).bit_length() + 32*count


def _nal_fit_heads(z, t, mode, penalty=.065, max_parents=8):
    """Fit readout proposals in calibrated coordinates; choose support by fit distortion plus coded bits."""
    import numpy as np
    z=np.asarray(z,dtype=float); t=np.asarray(t,dtype=float)
    zm=z.mean(axis=0); scale=z.std(axis=0)
    x=(z-zm)/np.where(scale>1e-8,scale,1.)
    yc=t-t.mean(axis=0)
    gram=x.T@x/len(x); cov=x.T@yc/len(x)
    width,tasks=cov.shape
    if mode=='dense':
        coef=np.linalg.solve(gram + .003*np.eye(width), cov)
        counts=np.full(tasks,width)
    else:
        coef=np.zeros((width,tasks));counts=np.zeros(tasks,dtype=int)
        can_use=scale>1e-8
        for j in range(tasks):
            y=yc[:,j]; v=cov[:,j]
            chosen=[]; left=can_use.copy()
            best=float(np.mean(y*y)) + penalty*_nal_packet_bits(width,0)/32
            gradient=v.copy()
            for k in range(1,min(int(can_use.sum()),max_parents)+1):
                parent=int(np.argmax(np.where(left,abs(gradient),-1.)))
                left[parent]=False;chosen.append(parent)
                sub=gram[np.ix_(chosen,chosen)]
                solution=np.linalg.solve(sub+.003*np.eye(k),v[chosen])
                loss=np.mean((x[:,chosen]@solution-y)**2)
                obj=loss+penalty*_nal_packet_bits(width,k)/32
                if obj < best:
                    best=obj;coef[:,j]=0;coef[chosen,j]=solution;counts[j]=k
                gradient=v-gram[:,chosen]@solution
    coef=coef/np.where(scale>1e-8,scale,1.)[:,None]
    coef=coef.astype(np.float32).astype(float)
    bias=(t.mean(0)-zm@coef).astype(np.float32).astype(float)
    return coef,bias,counts


def _nal_train_hidden(hfit, hval, yfit, yval, start, mode, topk=8, steps=180):
    """Fit with activations and numerical task outputs only, with paired starts. No labels or bit inputs."""
    import numpy as np
    p={k:np.asarray(v,dtype=float).copy() for k,v in start.items()}
    if mode not in ('sae','dense','rate'):
        raise ValueError('Invalid dictionary training mode.')
    usable=(np.isfinite(yfit).sum(0)>2)&(np.nanstd(yfit,axis=0)>1e-8)&(np.isfinite(yval).sum(0)>0)
    if not np.any(usable):
        raise ValueError('At least one varying, observed training task is required.')
    yfit=yfit[:,usable]; yval=yval[:,usable]
    teacher_scale=np.nanstd(yfit,axis=0)
    ym=np.nanmean(yfit,axis=0)
    teacher_scale=np.where(teacher_scale>1e-9,teacher_scale,1.)
    yt=(yfit-ym)/teacher_scale
    observed=np.isfinite(yt); masked=not observed.all()
    norm=observed.sum(0)*yt.shape[1]
    yv=(yval-ym)/teacher_scale
    # Relative reconstruction loss has fixed weight over ALL compared runs.
    hvar=max(1e-7,float(np.mean(np.var(hfit,axis=0))))
    avg={k:np.zeros_like(v) for k,v in p.items()};sq={k:np.zeros_like(v) for k,v in p.items()}
    minimum=np.inf;best_epoch=0;best=None
    for i in range(steps+1):
        z=matched_sae_codes(hfit,p,topk)
        if i%10==0:
            if mode!='sae':
                if masked:
                    heads=[_nal_fit_heads(z[sel],yt[sel,j:j+1],mode) for j,sel in enumerate(observed.T)]
                    a=np.column_stack([q[0][:,0] for q in heads]);b=np.array([q[1][0] for q in heads])
                    counts=np.array([q[2][0] for q in heads])
                else: a,b,counts=_nal_fit_heads(z,yt,mode)
            zv=matched_sae_codes(hval,p,topk)
            value=.35*np.mean((zv@p['P'].T+p['d']-hval)**2)/hvar
            if mode!='sae':
                value+=np.nanmean(np.nanmean((zv@a+b-yv)**2,axis=0))
                if mode=='rate':
                    value+=.065*np.mean([_nal_packet_bits(z.shape[1],int(q)) for q in counts])/32
            if value < minimum:
                best={k:v.astype(np.float32).copy() for k,v in p.items()}
                minimum=float(value);best_epoch=i
        if i==steps: break
        residual=z@p['P'].T+p['d']-hfit
        dr=.35*2*residual/(residual.size*hvar)
        dz=dr@p['P']
        if mode!='sae':
            # Re-estimate the optimal intercept for the current scale between support refits.
            delta=z@a+b-yt
            dz += (2*np.where(observed,delta,0.)/norm)@a.T
        dg=dz*(z>0)
        grads=dict(D=dg.T@hfit,e=dg.sum(0),P=dr.T@z,d=dr.sum(0))
        for name,g in grads.items():
            g=g*min(1.,3./max(1e-12,np.linalg.norm(g)))
            avg[name]=.9*avg[name]+.1*g;sq[name]=.999*sq[name]+.001*g*g
            p[name]-=.0025*(avg[name]/(1-.9**(i+1)))/(np.sqrt(sq[name]/(1-.999**(i+1)))+1e-8)
    return best,dict(training_mode=mode,checkpoint=int(best_epoch),validation_objective=minimum,training_head_count=int(usable.sum()))


def _nal_mix_bank(atom_values, seed):
    """Construct indirect task outputs for the optional weak-supervision condition; exclude singleton targets."""
    from itertools import combinations
    import numpy as np
    rng=np.random.default_rng(seed);width=atom_values.shape[1]
    pairs=list(combinations(range(width),2));rng.shuffle(pairs)
    held=pairs[:max(1,len(pairs)//3)] if width>=3 else pairs
    seen=pairs[len(held):] if width>=3 else pairs
    def sample(supports,n):
        co=np.zeros((width,n))
        for j in range(n):
            ids=np.array(supports[j%len(supports)])
            weights=rng.uniform(.65,1.35,len(ids))*rng.choice([-1,1],size=len(ids))
            co[ids,j]=weights/np.linalg.norm(weights)
        return atom_values@co
    return sample(seen,12),sample(held,12),dict(train_supports=[list(x) for x in seen],
                                                new_supports=[list(x) for x in held],
                                                disjoint_supports=width>=3)


def _nal_eval_hidden(codes, params, h, w, truth, t, fit, val, test, seen, unseen, new_mix, eval_mix, new_symbols=None):
    """All semantic quantities are evaluated after freezing D. Readout supports are chosen without test rows."""
    import numpy as np
    refit_rows=np.asarray(fit)
    fit_corr=_clause_correlation(codes[fit],truth[fit]); matched=_fit_clause_matches(fit_corr)
    eval_corr=_clause_correlation(codes[test],truth[test])
    scores=[float(np.sign(fit_corr[m,j])*eval_corr[m,j]) if m>=0 else 0. for j,m in enumerate(matched)]
    w_pred=codes@(w['W2'] @ params['P']).T+(w['W2']@params['d']+w['b2'])
    def classify(v):return (np.maximum(v,0)@w['W3'].T+w['b3']).argmax(1)
    dense_error=w_pred-t
    def check_accuracy(a,ix):
        return int(np.sum(classify(a[ix])!=classify(t[ix])))
    target=np.column_stack((t,new_mix)) if eval_mix else t
    count_w=t.shape[1]
    n_primary=target.shape[1]
    if new_symbols is not None: target=np.column_stack((target,new_symbols))
    paths=affine_parent_path(codes,target,refit_rows)
    scale=target[fit].std(0);scale=np.where(scale>1e-8,scale,1.)
    def err(ix):
        return np.sqrt(np.mean(((paths[:,ix]-target[ix][None,:,:])/scale[None,None,:])**2,axis=1))
    ev,et=err(val),err(test)
    # Compute actual decodable float32 messages for per-row supports along the same search path.
    # The separate routine directly produces each support and its serialized weights.
    packet=_nal_rate_rows(codes,target,fit,val,test)
    summaries={}
    banks=[('seen_native',seen),('unseen_native',unseen)]
    if eval_mix: banks.append(('unseen_mixtures',np.arange(count_w,n_primary)))
    if new_symbols is not None: banks.append(('unseen_symbol_mixtures',np.arange(n_primary,target.shape[1])))
    for bank,ids in banks:
        summaries[bank]=dict(two_parent_rms=float(np.sqrt(np.mean(et[min(2,len(et)-1),ids]**2))),
                             dense_rms=float(np.sqrt(np.mean(et[-1,ids]**2))))
        for eps in (.1,.2,.3):
            vals=[packet[j][str(eps)] for j in ids]
            passed=[v for v in vals if v['test_pass']]
            summaries[bank][str(eps)]=dict(total=len(vals),passing=len(passed),
                     mean_bits=float(np.mean([q['bits'] for q in passed])) if passed else None)
    controlled={}
    for eps in (.1,.2,.3):
        choices=[packet[j][str(eps)] for j in range(count_w)]
        reached=all(k['test_pass'] for k in choices)
        if all(k['weights'] is not None for k in choices):
            pred=np.column_stack([codes@np.asarray(v['weights'])+v['bias'] for v in choices])
            errcount=check_accuracy(pred,test)
            cube_errcount=check_accuracy(pred,np.arange(len(t)))
            cube_worst=float(np.max(np.sqrt(np.mean(((pred-t)/scale[:count_w])**2,axis=0))))
        else: errcount=None;cube_errcount=None;cube_worst=None
        controlled[str(eps)]=dict(all_rows_pass=reached,decision_errors=errcount,
                                  total_bits=int(sum(p['bits'] for p in choices)) if reached else None,
                                  exact_decisions_and_row_fidelity=bool(reached and errcount==0),
                                  cube_errors=cube_errcount,cube_worst_nrmse=cube_worst,
                                  cube_exact_and_row_fidelity=bool(cube_errcount==0 and cube_worst is not None and cube_worst<=eps),
                                  cube_total_bits=int(sum(p['bits'] for p in choices)) if all(p['bits'] is not None for p in choices)
                                                  and cube_errcount==0 and cube_worst<=eps else None)
    return dict(recovery=float(np.mean(scores)),per_clause=scores,matched_axes=matched.tolist(),
                live=int(np.any(codes[test]>0,axis=0).sum()),active=float(np.mean((codes[test]>0).sum(1))),
                reconstruction_nrmse=float(np.sqrt(np.mean((codes[test]@params['P'].T+params['d']-h[test])**2)/
                                                 max(1e-12,np.var(h[fit],axis=0).mean()))),
                native_w_nrmse=float(np.sqrt(np.mean((dense_error[test]/scale[:count_w])**2))),
                native_decision_errors_test=check_accuracy(w_pred,test),native_decision_errors_cube=check_accuracy(w_pred,np.arange(len(t))),
                test_rows=len(test),heads=summaries,controlled=controlled,
                new_head_rates=[{key:{k:v for k,v in point.items() if k not in ('weights','bias')} for key,point in row.items()}
                                for row in packet])


def _nal_rate_rows(z,t,fit,val,test):
    """Reconstructible float32 affine heads. OMP supports plus full support. Bits, feasibility and errors by head."""
    import numpy as np
    width=z.shape[1]; zm=z[fit].mean(0);sd=z[fit].std(0);good=sd>1e-8
    x=(z-zm)/np.where(good,sd,1.); tm=t[fit].mean(0);ts=t[fit].std(0);ts=np.where(ts>1e-8,ts,1.)
    xc=x[fit]; sy=(t[fit]-tm)/ts;gram=xc.T@xc/len(fit);cov=xc.T@sy/len(fit)
    result=[]
    for j in range(t.shape[1]):
        available=good.copy();chosen=[];v=cov[:,j];grad=v
        candidates=[]
        for k in range(int(good.sum())+1):
            co=np.zeros(width)
            if k:
                idx=int(np.argmax(np.where(available,abs(grad),-1.)))
                available[idx]=False;chosen.append(idx)
                sub=gram[np.ix_(chosen,chosen)]
                beta=np.linalg.lstsq(sub,v[chosen],rcond=1e-10)[0]
                grad=v-gram[:,chosen]@beta
                co[chosen]=beta*ts[j]/sd[chosen]
            co=co.astype(np.float32).astype(float)
            intercept=float(np.float32(tm[j]-zm@co))
            errs=((z@co+intercept-t[:,j])/ts[j])**2
            candidates.append((int(_nal_packet_bits(width,k)),float(np.sqrt(errs[val].mean())),float(np.sqrt(errs[test].mean())),co,intercept,k))
        out={}
        for eps in (.1,.2,.3):
            choices=[s for s in candidates if s[1]<=.8*eps]
            if choices:
                bits,ve,te,co,b,k=min(choices,key=lambda s:(s[0],s[1]))
                out[str(eps)]=dict(bits=bits,k=k,val_nrmse=ve,test_nrmse=te,test_pass=bool(te<=eps),weights=co.tolist(),bias=b)
            else:
                out[str(eps)]=dict(bits=None,k=None,val_nrmse=None,test_nrmse=None,test_pass=False,weights=None,bias=None)
        result.append(out)
    return result


def _nal_clamp_tasks(bits, w, preactivation):
    """Query the frozen model on original and clamped assignments for all eight bits, irrespective of the formula."""
    import numpy as np
    cube=np.asarray(bits,dtype=int)
    if len(cube)!=2**cube.shape[1] or len(np.unique(cube,axis=0))!=len(cube):
        raise ValueError('A complete Boolean cube is required.')
    ids=cube @ (2**np.arange(cube.shape[1]))
    inverse=np.argsort(ids)
    labels=(np.maximum(preactivation,0)@w['W3'].T+w['b3']).argmax(1).astype(float)
    to=[];out=[]
    for bit in range(cube.shape[1]):
        for setting in (0,1):
            loc=inverse[ids + (setting-cube[:,bit])*(2**bit)]
            assert np.all(cube[loc,bit]==setting)
            to.append(loc);out.append(labels[loc]-labels)
    return np.column_stack(to),np.column_stack(out)


def _nal_clamp_mask(response,endpoint,base):
    """Only use teacher queries whose two endpoints lie within the current data partition."""
    import numpy as np
    return np.where(np.isin(endpoint[base],base),response[base],np.nan)


def _nal_discover_symbols(bits, w_decisions, fit, seed):
    """Freeze the cheapest exact local-predicate circuit on input/output rows alone."""
    import numpy as np
    fitted=_fit_blind_logic(bits[fit],w_decisions[fit,None].astype(bool),seed,
                            capacity=16,audit_optima=True,max_or_parents=4)
    if not fitted['feasible']:
        return None,dict(feasible=False)
    names,table=_blind_lut_catalogue(bits)
    head=fitted['heads'][0]
    pred=_evaluate_logic_head(table,head)
    if not np.array_equal(pred[fit],w_decisions[fit]):
        raise ArithmeticError('Symbolic training program did not reproduce every training decision.')
    ids=fitted['ids']
    return table[:,ids].astype(float),dict(feasible=True,ids=ids,
            local_predicates=[list(names[j]) for j in ids],head=head,
            cost_bits=fitted['dictionary_bits']+fitted['training_head_bits'],exclusions=fitted['exclusions'],
            optimality_gap=fitted['optimality_gap'],cube_label_errors=int(np.sum(pred!=w_decisions)),
            predictions=pred.astype(int).tolist())


def _nal_one_trial(info, replicate, steps):
    import numpy as np
    name,family,h,w,truth,bits,rewired,symbolic=info
    h=np.asarray(h,dtype=np.float64)
    t=h@w['W2'].T+w['b2']
    split_seed=19403+replicate//2
    fit,val,test=np.split(np.random.default_rng(split_seed).permutation(len(h)),[128,192])
    varying=np.flatnonzero(t[fit].std(0)>1e-6)
    tasks=np.random.default_rng(86017+replicate//2).permutation(varying)
    seen,unseen=np.array_split(tasks,2)
    if not len(unseen):raise ValueError('Two nonconstant native teacher outputs are needed.')
    mix,mixheld,bank=_nal_mix_bank(truth,26033+replicate//2)
    endpoint,response=_nal_clamp_tasks(bits,w,t)
    clamp_seen=np.random.default_rng(49271+replicate//2).permutation(bits.shape[1])[:6]
    clamp_cols=np.ravel(np.column_stack([2*clamp_seen,2*clamp_seen+1]))
    cf=_nal_clamp_mask(response[:,clamp_cols],endpoint[:,clamp_cols],fit)
    cv=_nal_clamp_mask(response[:,clamp_cols],endpoint[:,clamp_cols],val)
    start=train_matched_input_sae(h[fit],90311+replicate,steps=350)
    records=[]
    standard=[('sae','sae',t[:,seen]),('native_dense','dense',t[:,seen]),('native_rate','rate',t[:,seen]),
              ('mixture_dense','dense',mix),('mixture_rate','rate',mix)]
    design=[(label,mode,y[fit],y[val]) for label,mode,y in standard]
    design.extend([('intervention_dense','dense',cf,cv),('intervention_rate','rate',cf,cv)])
    if rewired is not None:
        rewired_mix,_,_=_nal_mix_bank(rewired,26033+replicate//2)
        design.append(('rewired_rate','rate',rewired_mix[fit],rewired_mix[val]))
    new_symbols=None
    inferred,symbol_info=symbolic[replicate//2]
    symbol_info=dict(symbol_info)
    if inferred is not None:
        known=np.asarray(symbol_info.pop('predictions'))
        native_labels=(np.maximum(t,0)@w['W3'].T+w['b3']).argmax(1)
        symbol_info['heldout_label_errors']=int(np.sum(known[test]!=native_labels[test]))
        # Post hoc diagnostics. Signs and coordinate ordering cannot change the frozen dictionary.
        matches=np.array([[np.array_equal(atom,found) or np.array_equal(1-atom,found)
                           for found in inferred.T] for atom in truth.T])
        symbol_info['true_clause_recall']=float(np.mean(np.any(matches,axis=1)))
        symbol_info['true_clause_precision']=float(np.mean(np.any(matches,axis=0)))
        if inferred.shape[1]>=2:
            generated,new_symbols,inferred_bank=_nal_mix_bank(inferred,26033+replicate//2)
            symbol_info['compound_task_source']=inferred_bank
            design.extend([('symbol_dense','dense',generated[fit],generated[val]),
                           ('symbol_rate','rate',generated[fit],generated[val])])
        else: symbol_info['skipped_reason']='Only one inferred symbol; a two-symbol task is unavailable.'
    for label,mode,yfit,yval in design:
        p,meta=_nal_train_hidden(h[fit],h[val],yfit,yval,start,mode,steps=steps)
        codes=matched_sae_codes(h,p,8)
        summary=_nal_eval_hidden(codes,p,h,w,truth,t,fit,val,test,seen,unseen,mixheld,True,new_symbols)
        # Fit genuinely unseen clamp readouts after freeze. Preserve input partitions at both query endpoints.
        clamp_new=np.setdiff1d(np.arange(response.shape[1]),clamp_cols)
        evaluated=[]
        for col in clamp_new:
            part=[base[np.isin(endpoint[base,col],base)] for base in (fit,val,test)]
            fi,vi,ti=part
            raw=response[:,col:col+1];sc=float(np.std(raw[fi]))
            if sc<1e-8 or min(len(fi),len(vi),len(ti))<3:continue
            zt,bt,_=_nal_fit_heads(codes[fi],raw[fi],'rate',penalty=0.,max_parents=2)
            nmse=float(np.mean(((codes[ti]@zt+bt-raw[ti])/sc)**2))
            evaluated.append(dict(clamp_column=int(col),test_n=len(ti),two_parent_nmse=nmse))
        summary['unseen_clamp_probes']=evaluated
        if rewired is not None:
            mf=_clause_correlation(codes[fit],rewired[fit]);mo=_clause_correlation(codes[test],rewired[test])
            mi=_fit_clause_matches(mf)
            summary['rewired_recovery']=float(np.mean([np.sign(mf[m,j])*mo[m,j] if m>=0 else 0 for j,m in enumerate(mi)]))
        records.append(dict(method=label,**meta,**summary,frozen_dictionary={k:v.tolist() for k,v in p.items()}))
    return dict(network=name,family=family,seed=replicate,symbol_discovery=symbol_info,input_split_seed=split_seed,fit_ids=fit.tolist(),
                validation_ids=val.tolist(),test_ids=test.tolist(),seen_W_rows=seen.tolist(),unseen_W_rows=unseen.tolist(),
                task_bank=bank,clamped_training_bits=clamp_seen.tolist(),clamp_training_output_count=int(np.isfinite(cf).sum()),
                clamp_possible_outputs=int(cf.size),runs=records)


def _nal_worker(job):
    return _nal_one_trial(*job)


def run_actual_blind_learning(blind_pack, private_pack, replica_pack, prior_results, workers=1, repeats=8, steps=180):
    """Train equal-architecture task-cost dictionaries on the frozen DNF/CNF project networks."""
    from pathlib import Path
    import json,zipfile,numpy as np
    from threadpoolctl import threadpool_limits
    cases=[]
    bits,clauses,ex,maps,_=load_saved_dnf_state(blind_pack,private_pack,8)
    def register(name,family,b,cl,h,w):
        truth=np.column_stack([dnf_y(b,[term]) for term in cl]) if family=='DNF' else _tc_inputs(cl)[1]
        # Deterministically exchange the second literal with the following clause's second literal;
        # every literal and its sign is preserved, all pairings change.
        mirror=[[term[0],cl[(j+1)%len(cl)][1]] for j,term in enumerate(cl)]
        rewired=np.column_stack([dnf_y(b,[term]) for term in mirror]) if family=='DNF' else _tc_inputs(mirror)[1]
        cases.append((name,family,h,{k:np.asarray(v,dtype=float) for k,v in w.items()},
                      np.asarray(truth,dtype=float),np.asarray(b),np.asarray(rewired,dtype=float)))
    register('original','DNF',bits,clauses,ex['h1'],maps['w'])
    for name,b,cl,h,e,m in matched_replica_teachers(replica_pack):
        register(name,'DNF',b,cl,h,m['w'])
    with zipfile.ZipFile(Path(prior_results)) as z:
        previous=json.loads(z.read('trained_cnf.json'))
    for old in previous['cases']:
        w={k:np.asarray(v) for k,v in old['weights'].items()}
        b,_,_=_tc_inputs(old['clauses']);h=np.maximum(1.5*b.astype(float)@w['W1'].T+w['b1'],0)
        register(old['name'],'CNF',b,old['clauses'],h,w)
    jobs=[]
    for c in cases:
        _,_,h,w,_,bits,_=c
        t=np.asarray(h,dtype=float)@w['W2'].T+w['b2']
        decisions=(np.maximum(t,0)@w['W3'].T+w['b3']).argmax(axis=1)
        symbolic=[]
        for split in range((repeats+1)//2):
            seed=19403+split
            ids=np.random.default_rng(seed).permutation(len(bits))[:128]
            symbolic.append(_nal_discover_symbols(bits,decisions,ids,seed))
        jobs.extend(((*c,symbolic),rep,steps) for rep in range(repeats))
    with threadpool_limits(limits=1):
        if workers>1:
            from multiprocessing import get_context,get_all_start_methods
            if 'fork' not in get_all_start_methods():raise ValueError('Use workers=1 on platforms without fork.')
            with get_context('fork').Pool(workers) as pool:records=pool.map(_nal_worker,jobs)
        else: records=[_nal_worker(job) for job in jobs]
    return dict(protocol=dict(width=32,gate_topk=8,steps=steps,warm_start_steps=350,steps_per_head_fit=10,
                              sparse_head_penalty_per_32bits=.065,reconstruction_weight=.35,
                              clamp_protocol='Teacher argmax change under six randomly chosen raw-bit clamps (both settings), every train and validation query masked unless BOTH endpoint assignments belong to its own partition; direction IDs chosen before seeing any formula.',
                              rewired_control='Cyclically exchange clause second literals preserving signs and widths, train rate method on 12 mixed rewired tasks, score both true and rewired axes after freeze.',
                              symbolic='Two-stage teacher-only local-predicate dictionary, fit to 128 pairs of raw bits and teacher class decisions. Minimize exact dictionary+one circuit length in declared language, freeze inferred axes and use signed mixtures of those inferred axes for TopK training. True clause matches only scored after symbolic optimization.',
                              target_precision='raw float32',dictionary_cost='Fixed dense float32 gated encoder; identical shape within each teacher.',
                              support_search='OMP, with dense ridge for the dense control. Independent held-out parent curves are exhaustive for k<=3.',
                              fit_val_test=[128,64,64],two_inits_per_split=True,
                              semantic_matching='fit Hungarian signed Pearson, evaluated on 64 further assignments after freeze',
                              secondary_supervision='12 two-clause signed continuous mixtures, no direct single-clause label; disjoint pair supports at three or more clauses.'),
                records=records)

# %% Run the full dictionary-learning experiment
DISCOVERY_SUITES = ('logic', 'mixed-boolean', 'continuous', 'trained-networks')

def run_dictionary_discovery(suite, output, blind_pack=None, private_pack=None,
                             replica_pack=None, prior_results=None, workers=1):
    """Train dictionaries using task outputs. Write the audit of frozen features and readouts."""
    import os
    import platform
    import tempfile
    from importlib.metadata import version
    from threadpoolctl import threadpool_limits

    if suite != 'all' and suite not in DISCOVERY_SUITES:
        raise ValueError(f'Choose from {DISCOVERY_SUITES} or all')
    if workers < 1:
        raise ValueError('workers must be positive')
    selected = DISCOVERY_SUITES if suite == 'all' else (suite,)
    output = Path(output)
    if 'trained-networks' in selected:
        sources = dict(blind_pack=blind_pack, private_pack=private_pack,
                       replica_pack=replica_pack, prior_results=prior_results)
        missing = [n for n, f in sources.items() if f is None or not Path(f).is_file()]
        if missing:
            raise ValueError('Trained-network discovery requires the original archives: '+', '.join(missing))
        if any(Path(f).resolve() == output.resolve() for f in sources.values()):
            raise ValueError('Select an output ZIP distinct from the input archives.')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent,delete=False) as f:
        temp = Path(f.name)
    try:
        with threadpool_limits(limits=1), zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
            def save(name, value):
                z.writestr(name, json.dumps(value, default=serial, allow_nan=False))
            save('protocol.json',dict(suites=list(selected),python=platform.python_version(),
                 packages={p:version(p) for p in ('numpy','scipy','scikit-learn','threadpoolctl')},
                 question='Does dictionary-plus-readout cost lead to interpretable reusable features?',
                 primary_endpoints=['held-out semantic agreement','new-task description length at declared fidelity','fraction of tasks and dictionaries meeting fidelity'],
                 supervision='Exact Boolean programs see raw inputs and compound decisions. Mixed-coordinate learning sees sensors and compound task outputs. Native teacher training sees activations and original training-row targets. Additional intervention and mixture arms are labelled in trained_networks.json.',
                 reading='Method-specific coefficient codes and primitive dictionaries differ. Compare bits within the same benchmark and fidelity. Learn/selection/test task and example seeds are in the suite records.'))
            if 'logic' in selected:
                save('exact_boolean_programs.json',run_blind_logic_study())
            if 'mixed-boolean' in selected:
                save('mixed_boolean.json',run_blind_boolean_learning())
            if 'continuous' in selected:
                save('continuous_and_real.json',run_blind_continuous_study())
            if 'trained-networks' in selected:
                save('trained_networks.json',run_actual_blind_learning(blind_pack,private_pack,replica_pack,prior_results,workers=workers))
        os.replace(temp,output)
    finally:
        temp.unlink(missing_ok=True)
    return output

# %% Finite affine messages and task-aware SAE training
import math
import numpy as np


def rate_sae_head_bits(width, count):
    """Bits for a raw binary32 intercept, size, combinatorial support rank and weights."""
    return 32 + int(width).bit_length() + (math.comb(int(width), int(count))-1).bit_length() + 32*int(count)


def rate_sae_encode_head(width, indices, weights, intercept):
    """Serialize the finite head family; only byte-padding at the end is excluded from rate."""
    import struct
    raw_ids = [int(j) for j in indices]
    ids = sorted(raw_ids)
    if width < 1 or len(set(ids)) != len(ids) or any(j<0 or j>=width for j in ids) or len(weights)!=len(ids):
        raise ValueError('Invalid affine head dimensions')
    weights = dict(zip(raw_ids, weights))
    if not np.all(np.isfinite(np.asarray([intercept]+list(weights.values()),dtype=np.float32))):
        raise ValueError('Head parameters must be representable in binary32')
    k = len(ids)
    rank = sum(math.comb(j,i+1) for i,j in enumerate(ids))
    rank_bits = (math.comb(width,k)-1).bit_length()
    stream = int.from_bytes(struct.pack('>f',float(intercept)),'big')
    stream = (stream << width.bit_length()) | k
    stream = (stream << rank_bits) | rank
    for j in ids:
        stream = (stream << 32) | int.from_bytes(struct.pack('>f',float(weights[j])),'big')
    nbits = rate_sae_head_bits(width,k)
    nbytes = (nbits+7)//8
    return (stream << (nbytes*8-nbits)).to_bytes(nbytes,'big'), nbits


def rate_sae_decode_head(width, data):
    """Recover support, float32 coefficients and bias from a rate_sae_encode_head message."""
    import struct
    if width < 1 or len(data)*8 < 32+width.bit_length():
        raise ValueError('Incomplete affine head')
    raw = int.from_bytes(data,'big')
    position = len(data)*8
    def read(n):
        nonlocal position
        position -= n
        return (raw >> position) & ((1<<n)-1)
    bias = struct.unpack('>f',read(32).to_bytes(4,'big'))[0]
    k = read(width.bit_length())
    if k > width or len(data)!=(rate_sae_head_bits(width,k)+7)//8:
        raise ValueError('Invalid support size or packet length')
    count = math.comb(width,k)
    rank = read((count-1).bit_length())
    if rank >= count:
        raise ValueError('Invalid support rank')
    ids = [0]*k
    j = width-1
    for i in range(k,0,-1):
        while math.comb(j,i)>rank:
            j-=1
        ids[i-1]=j
        rank-=math.comb(j,i)
        j-=1
    weights = [struct.unpack('>f',read(32).to_bytes(4,'big'))[0] for _ in range(k)]
    if read(position)!=0 or not np.isfinite([bias]+weights).all():
        raise ValueError('Noncanonical padding or nonfinite affine head')
    return ids, weights, bias


def _rs_design(zs,zq):
    mean = zs.mean(axis=0)
    centered = zs-mean
    norm = np.linalg.norm(centered,axis=0)
    live = np.flatnonzero((np.ptp(zs,axis=0)>0) & (norm>0))
    safe = np.where(norm>0,norm,1.)
    unit = centered/safe
    return dict(zs=zs,zq=zq,mean=mean,norm=safe,live=live,xc=centered,
                unit=unit,gram=unit.T@unit)


def _rs_candidates(des, ys, ridge=.012, max_sparse=6, dense_only=False):
    """Forward candidate path and a full-live support. Supports use inner fitting inputs only."""
    width=des['zs'].shape[1]
    live=des['live']
    mean_y=float(ys.mean())
    yc=ys-mean_y
    corr=des['unit'].T@yc
    def candidate(ids):
        ids=np.asarray(ids,dtype=int)
        if len(ids):
            gram=des['gram'][np.ix_(ids,ids)]+ridge*np.eye(len(ids))
            a=np.linalg.solve(gram,corr[ids])
            beta=a/des['norm'][ids]
        else:
            gram=np.empty((0,0))
            beta=np.empty(0);a=beta
        intercept=mean_y-des['mean'][ids]@beta
        wf=beta.astype(np.float32).astype(float)
        bf=float(np.float32(intercept))
        return dict(ids=ids,beta=beta,gram=gram,w=wf,b=bf,bits=rate_sae_head_bits(width,len(ids))),a
    if dense_only:
        return [candidate(live)[0]]
    models=[candidate([])[0]]
    ids=[]
    eligible=np.zeros(width,dtype=bool);eligible[live]=True
    residual=corr.copy()
    for _ in range(min(max_sparse,len(live))):
        j=int(np.argmax(np.where(eligible,abs(residual),-np.inf)))
        ids.append(j);eligible[j]=False
        model,a=candidate(ids)
        models.append(model)
        residual=corr-des['gram'][:,ids]@a
    if eligible.any():
        models.append(candidate(live)[0])
    return models


def _rs_predict(features, model):
    return features[:,model['ids']]@model['w']+model['b']


def _rs_variation(y):
    value=float(np.std(y))
    return value if value>1e-12 else 1.


def _rs_pullback(des, ys, model, upstream):
    """Implicit derivative on a fixed support; coefficient rounding uses a straight-through gradient."""
    ids=model['ids']; beta=model['beta']
    if not len(ids):
        return np.zeros((len(ys),0)),np.zeros((len(upstream),0))
    sc=des['norm'][ids]
    x=des['xc'][:,ids]
    v=des['zq'][:,ids]-des['mean'][ids]
    adj=np.linalg.solve(model['gram'],(v.T@upstream)/sc)/sc
    # The relative ridge penalty is ridge * sum_j ||x_j||^2 * beta_j^2.
    ridge=float(model['gram'][0,0]-des['gram'][ids[0],ids[0]])
    centered_grad=(ys-ys.mean()-x@beta)[:,None]*adj - (x@adj)[:,None]*beta
    centered_grad-=2*ridge*x*(adj*beta)
    support_grad=centered_grad-centered_grad.mean(0)-upstream.sum()*beta/len(ys)
    query_grad=upstream[:,None]*model['w']
    return support_grad,query_grad


def _rs_checkpoint(zs, ys, zq, yq, epsilon, ridge, max_sparse):
    design=_rs_design(zs,zq)
    records=[]
    for j in range(ys.shape[1]):
        opts=_rs_candidates(design,ys[:,j],ridge,max_sparse)
        scale=_rs_variation(ys[:,j])
        errors=[float(np.sqrt(np.mean((_rs_predict(zq,m)-yq[:,j])**2))/scale) for m in opts]
        feasible=[i for i,err in enumerate(errors) if err<=epsilon]
        if feasible:
            i=min(feasible,key=lambda i:(opts[i]['bits'],errors[i]))
        else:
            i=int(np.argmin(errors))
        records.append(dict(passed=bool(feasible),bits=int(opts[i]['bits']),parents=len(opts[i]['ids']),
                            nrmse=errors[i]))
    passing=[r['bits'] for r in records if r['passed']]
    return dict(tasks=records,passed=len(passing),total=len(records),
                mean_passing_bits=float(np.mean(passing)) if passing else None,
                mean_error=float(np.mean([r['nrmse'] for r in records])))


def train_rate_sae(h_train, train_targets, h_valid, valid_targets_train, valid_targets_valid, *,
                   start, seed=0, topk=8, steps=72, epsilon=.2, reconstruction_budget=None,
                   mode='rate', tasks_per_step=4, episode_size=96, future_tasks=128,
                   ridge=.012, max_sparse=6, lr=.002, checkpoint_interval=9, fidelity_check=None):
    """Fit a Top-K SAE by episodic sparse readout cost with reconstruction-constrained selection.

    train_targets and valid_targets_train are on h_train, in independent task banks.
    valid_targets_valid supplies those validation task outputs on h_valid. Evaluation tasks
    and final test inputs stay outside this interface. start is a previously fitted SAE.
    mode in {rate, dense, reconstruction}. The literal bits are discrete. Within regions of
    constant support we differentiate through a normalized ridge fit from support examples
    to query predictions. Backward treats binary32 rounding as the identity. Checkpoint
    selection measures the finite-code budget on new tasks and validation inputs. epsilon
    is rowwise RMSE in units of the training-row SD (constant rows use unit scale).
    """
    h,y,hv,yvs,yvq=(np.asarray(a,dtype=float) for a in
                     (h_train,train_targets,h_valid,valid_targets_train,valid_targets_valid))
    if (any(a.ndim!=2 or a.size==0 or not np.isfinite(a).all() for a in (h,y,hv,yvs,yvq))
        or h.shape[1]!=hv.shape[1] or h.shape[0]!=y.shape[0] or h.shape[0]!=yvs.shape[0]
        or hv.shape[0]!=yvq.shape[0] or yvs.shape[1]!=yvq.shape[1] or len(h)<6):
        raise ValueError('Provide aligned, nonempty finite observation and task matrices; at least six fit rows.')
    if (mode not in ('rate','dense','reconstruction') or steps<0 or epsilon<=0 or episode_size<6
        or tasks_per_step<1 or future_tasks<1 or ridge<=0 or checkpoint_interval<1 or lr<=0 or max_sparse<1):
        raise ValueError('Invalid episodic SAE configuration')
    params={k:np.asarray(start[k],dtype=float).copy() for k in ('D','e','P','d')}
    d=h.shape[1];width=params['D'].shape[0]
    if (params['D'].shape!=(width,d) or params['P'].shape!=(d,width) or
        params['d'].shape!=(d,) or params['e'].shape!=(width,) or not 1<=topk<=width
        or not all(np.isfinite(v).all() for v in params.values())):
        raise ValueError('Incompatible start dictionary')
    rgen=np.random.default_rng(seed)
    vari=max(1e-12,float(np.mean(np.var(h,axis=0))))
    def serialized():
        return {k:v.astype(np.float32) for k,v in params.items()}
    def reconstruction(p, rows):
        z=matched_sae_codes(rows,p,topk)
        return float(np.sqrt(np.mean((z@p['P'].T+p['d']-rows)**2)/vari))
    base=serialized()
    baseline=reconstruction(base,hv)
    budget=1.15*baseline if reconstruction_budget is None else float(reconstruction_budget)
    if not np.isfinite(budget) or budget<0:
        raise ValueError('The reconstruction budget must be finite and nonnegative')
    first={k:np.zeros_like(v) for k,v in params.items()}
    second={k:np.zeros_like(v) for k,v in params.items()}
    # lambda in bit-packets per unit squared output error (1 packet unit = 32 bits).
    multiplier=np.full(y.shape[1],16.,dtype=float)
    reco_weight=.45
    best_key=None; selected=None; history=[]
    temp=.18
    for step in range(steps+1):
        if step%checkpoint_interval==0 or step==steps:
            p=serialized()
            rec=reconstruction(p,hv)
            point=_rs_checkpoint(matched_sae_codes(h,p,topk),yvs,matched_sae_codes(hv,p,topk),yvq,
                                 epsilon,ridge,max_sparse)
            over=max(0.,rec-budget-1e-10)
            violation=0. if fidelity_check is None else float(fidelity_check(p))
            if not np.isfinite(violation) or violation<0:
                raise ValueError('fidelity_check must return a finite nonnegative constraint violation')
            if mode=='reconstruction':
                key=(violation>0,violation,rec)
            else:
                key=(violation>0,violation,over>0,over,point['total']-point['passed'],
                     point['mean_passing_bits'] or 0.,point['mean_error'],rec)
            history.append(dict(step=step,rec_nrmse=rec,rec_feasible=over==0,
                                fidelity_violation=violation,**point))
            if best_key is None or key<best_key:
                best_key=key; selected=p; best_row=len(history)-1
        if step==steps:break
        rows=rgen.permutation(len(h))[:min(len(h),episode_size)]
        n_support=max(3,2*len(rows)//3)
        chosen=rgen.choice(y.shape[1],size=min(tasks_per_step,y.shape[1]),replace=False)
        z=matched_sae_codes(h[rows],params,topk)
        diff=z@params['P'].T+params['d']-h[rows]
        rec_mse=np.mean(diff**2)/vari
        # Reconstruction distortion uses a dual penalty with a positive base weight.
        dr=2*(1. if mode=='reconstruction' else reco_weight)*diff/(diff.size*vari)
        dz=dr@params['P']
        if mode!='reconstruction':
            zs=z[:n_support]; zq=z[n_support:];des=_rs_design(zs,zq)
            for j in chosen:
                ys=y[rows[:n_support],j]
                yq=y[rows[n_support:],j]
                scale=_rs_variation(y[:,j])
                proposals=_rs_candidates(des,ys,ridge,max_sparse,mode=='dense')
                residuals=[_rs_predict(zq,m)-yq for m in proposals]
                loss=np.array([np.mean(r*r)/(scale*scale) for r in residuals])
                if mode=='rate':
                    energy=np.array([m['bits']/32. for m in proposals])+multiplier[j]*loss
                    prob=np.exp(-np.minimum((energy-energy.min())/temp,745.))
                    prob/=prob.sum()
                else:
                    prob=np.ones(1)
                for model,r,mass in zip(proposals,residuals,prob):
                    if mass<1e-9:continue
                    upstream=(2./(len(yq)*scale**2*len(chosen)))*mass*r
                    # One shared normalization leaves the bit price equal for all
                    # tasks while the per-task dual weights fidelity violations.
                    if mode=='rate':
                        upstream*=multiplier[j]/16.
                    gs,gq=_rs_pullback(des,ys,model,upstream)
                    ids=model['ids']
                    dz[:n_support,ids]+=gs;dz[n_support:,ids]+=gq
                if mode=='rate':
                    ratio=float(prob@loss)/epsilon**2
                    multiplier[j]=np.clip(multiplier[j]*np.exp(.05*np.clip(ratio-1.,-1.,2.)),2.,100.)
            reco_weight=float(np.clip(reco_weight*np.exp(.025*np.clip(rec_mse/max(budget**2,1e-12)-1.,-1.,2.)),.2,4.))
        gated=dz*(z>0)
        gradients=dict(D=gated.T@h[rows],e=gated.sum(0),P=dr.T@z,d=dr.sum(0))
        for k,g in gradients.items():
            g*=min(1.,2./max(np.linalg.norm(g),1e-12))
            first[k]=.9*first[k]+.1*g;second[k]=.999*second[k]+.001*g*g
            params[k]-=lr*(first[k]/(1-.9**(step+1)))/(np.sqrt(second[k]/(1-.999**(step+1)))+1e-8)
    encoder_bits=32*(params['D'].size+params['e'].size)
    autoencoder_bits=encoder_bits+32*(params['P'].size+params['d'].size)
    meta=dict(mode=mode,selected_step=history[best_row]['step'],selected_validation=history[best_row],
              warm_validation=history[0],rec_budget=budget,epsilon=epsilon,steps=steps,history=history,
              encoder_bits=encoder_bits,autoencoder_bits=autoencoder_bits,future_tasks=future_tasks,
              amortized_encoder_bits=encoder_bits/future_tasks,final_task_duals=multiplier.tolist(),
              final_rec_weight=reco_weight,episode_size=episode_size,tasks_per_step=tasks_per_step,
              ridge=ridge,max_sparse=max_sparse)
    return selected,meta


def _rs_unique_tasks(train, validation=None):
    """Give one vote to each distinct observed task function, preserving first occurrence."""
    values=np.asarray(train,dtype=float)
    joined=values if validation is None else np.vstack((values,validation))
    _,first=np.unique(joined.T,axis=0,return_index=True)
    return np.sort(first)


def select_simplicity_sae(candidates, h_train, h_valid, valid_targets_train, valid_targets_valid, *,
                          warm_start, topk=8, epsilon=.2, reconstruction_budget=None,
                          future_tasks=128, ridge=.012, max_sparse=6, fidelity_check=None,
                          encoder_costs=None):
    """Select an encoder using only calibration tasks and inputs, never concept labels.

    The warm model always competes. Fidelity and reconstruction constraints precede
    coverage. Among candidates solving the same number of calibration heads, compare
    amortized encoder plus mean passing head bits. Empty coverage uses distortion to
    rank candidates for diagnostics. Positive fidelity_check(params) is a violation;
    an optional callable may close over validation data only. A failed chosen guard
    or partial coverage is labeled in the returned record. Any shorter encoder_costs
    entries must correspond to a specified decodable model family at the stated price.
    """
    h,hv,ys,yq=(np.asarray(a,dtype=float) for a in
                (h_train,h_valid,valid_targets_train,valid_targets_valid))
    if (any(a.ndim!=2 or a.size==0 or not np.isfinite(a).all() for a in (h,hv,ys,yq))
        or len(h)!=len(ys) or len(hv)!=len(yq) or h.shape[1]!=hv.shape[1]
        or ys.shape[1]!=yq.shape[1] or future_tasks<=0 or epsilon<=0 or ridge<=0 or max_sparse<1):
        raise ValueError('Invalid calibration arrays or budgets')
    unique=_rs_unique_tasks(ys,yq)
    ys=ys[:,unique];yq=yq[:,unique]
    methods=dict(candidates)
    if 'warm' in methods and any(not np.array_equal(methods['warm'][k],warm_start[k]) for k in ('D','P','e','d')):
        raise ValueError('The reserved warm candidate must be the supplied warm_start')
    methods={'warm':warm_start,**methods}
    costs=encoder_costs or {}
    if set(costs)-set(methods):
        raise ValueError('An encoder cost refers to an absent candidate')
    variance=max(float(np.mean(np.var(h,axis=0))),1e-12)
    def distortion(params,codes):
        return float(np.sqrt(np.mean((codes@params['P'].T+params['d']-hv)**2)/variance))
    if reconstruction_budget is None:
        frozen={k:np.asarray(warm_start[k],dtype=np.float32) for k in ('D','P','e','d')}
        reconstruction_budget=1.15*distortion(frozen,matched_sae_codes(hv,frozen,topk))
    budget=float(reconstruction_budget)
    if budget<0 or not np.isfinite(budget):
        raise ValueError('The reconstruction budget must be finite and nonnegative')
    table={};best_key=None
    for name,params in methods.items():
        p={k:np.asarray(params[k],dtype=np.float32).copy() for k in ('D','P','e','d')}
        d=h.shape[1]; width=len(p['D'])
        if (not all(np.isfinite(a).all() for a in p.values()) or p['D'].shape!=(width,d)
            or p['e'].shape!=(width,) or p['P'].shape!=(d,width) or p['d'].shape!=(d,)
            or not 1<=topk<=width or width!=len(warm_start['D'])):
            raise ValueError(f'Invalid candidate shapes or values for {name}')
        zs=matched_sae_codes(h,p,topk);zq=matched_sae_codes(hv,p,topk)
        rec=distortion(p,zq)
        measure=_rs_checkpoint(zs,ys,zq,yq,epsilon,ridge,max_sparse)
        extra=0. if fidelity_check is None else float(fidelity_check(p))
        if not np.isfinite(extra) or extra<0:
            raise ValueError('fidelity_check must return a finite nonnegative constraint violation')
        encoder_bits=costs.get(name,2+32*(p['D'].size+p['e'].size))
        if not np.isfinite(encoder_bits) or encoder_bits<0 or int(encoder_bits)!=encoder_bits:
            raise ValueError('encoder_costs must supply nonnegative integer message lengths')
        amortized=encoder_bits/future_tasks
        total=amortized+measure['mean_passing_bits'] if measure['passed'] else None
        over=max(rec-budget-1e-10,0.)
        key=(extra>0,extra,over>0,over,measure['total']-measure['passed'],
             total if total is not None else measure['mean_error'],measure['mean_error'],rec)
        table[name]=dict(**measure,rec_nrmse=rec,encoder_bits=int(encoder_bits),
                         amortized_encoder_bits=amortized,validation_total_bits=total,
                         fidelity_violation=extra,constraints_pass=over==0 and extra==0)
        if best_key is None or key<best_key:
            best_key=key;best_name=name;best=p
    return best,dict(selected_method=best_name,rec_budget=budget,epsilon=epsilon,
                     validation_tasks_input=int(np.asarray(valid_targets_train).shape[1]),
                     unique_validation_tasks=unique.tolist(),future_tasks=future_tasks,
                     selected_validation=table[best_name],candidates=table)


def fit_simplicity_sae(h_train, train_targets, h_valid, valid_targets_train, valid_targets_valid, *,
                       width=32, topk=8, start=None, seed=0, steps=72, epsilon=.2,
                       reconstruction_budget=None, future_tasks=128, warm_steps=350,
                       fidelity_check=None, bipolar_proposals=True, extra_candidates=None, encoder_costs=None, **trainer_options):
    """Train a Top-K dictionary and select an affordable proposal using distinct calibration tasks.

    Supply held-out tasks to valid_targets_train/valid_targets_valid and reserve an
    additional final task set. The prior project's alternating greedy baseline gets only
    training-task observations. The reconstruction, greedy, and episodic proposals are
    all regraded with the same finite packets. Optional signed-pair identity and learned-basis
    proposals fit the same interface when input dimensions permit. All shape, Top-K and precision conventions
    are side information. Custom proposals must be trained without calibration/test leakage.
    """
    h=np.asarray(h_train,dtype=float);y=np.asarray(train_targets,dtype=float)
    if start is None:
        start=train_matched_input_sae(h,seed,width=width,topk=topk,steps=warm_steps)
    if y.ndim!=2 or y.shape[0]!=len(h) or y.shape[1]==0 or not np.isfinite(y).all():
        raise ValueError('Supply finite training task outputs on the training examples')
    train_ids=_rs_unique_tasks(y)
    valid_ids=_rs_unique_tasks(valid_targets_train,valid_targets_valid)
    yt=y[:,train_ids]
    vs=np.asarray(valid_targets_train)[:,valid_ids]
    vq=np.asarray(valid_targets_valid)[:,valid_ids]
    records={};models={}
    for name,mode in [('reconstruction','reconstruction'),('episodic','rate')]:
        models[name], records[name]=train_rate_sae(h,yt,h_valid,vs,vq,start=start,seed=seed,
                topk=topk,steps=steps,epsilon=epsilon,reconstruction_budget=reconstruction_budget,
                future_tasks=future_tasks,mode=mode,fidelity_check=fidelity_check,**trainer_options)
    # Keep all calibration-task labels out of the single-level baseline. Its proposed
    # checkpoint is the greedy training-objective winner, then graded alongside others.
    if np.any(np.std(yt,axis=0)>1e-8):
        models['greedy'], records['greedy']=_nal_train_hidden(h,h,yt,yt,start,'rate',topk=topk,steps=steps)
    all_costs={}
    if bipolar_proposals and len(start['D'])>=2*h.shape[1] and topk>=h.shape[1]:
        paired,paired_bits=bipolar_rate_candidates(h,yt,width=len(start['D']),topk=topk,seed=seed)
        models.update(paired)
        all_costs.update(paired_bits)
    if encoder_costs:
        all_costs.update(encoder_costs)
    if extra_candidates:
        if set(extra_candidates)&({'warm'}|set(models)):
            raise ValueError('Custom candidate names must be distinct')
        models.update(extra_candidates)
    best,report=select_simplicity_sae(models,h,h_valid,valid_targets_train,valid_targets_valid,
            warm_start=start,topk=topk,epsilon=epsilon,reconstruction_budget=reconstruction_budget,
            future_tasks=future_tasks,ridge=trainer_options.get('ridge',.012),
            max_sparse=trainer_options.get('max_sparse',6),fidelity_check=fidelity_check,
            encoder_costs=all_costs)
    report.update(proposal_training=records,training_task_count_input=int(y.shape[1]),
                  unique_training_tasks=train_ids.tolist())
    return best,report


def fit_rate_sae_readout(params, h_fit, y_fit, h_cal, y_cal, *, topk=8, epsilon=.2,
                         validation_factor=1., ridge=.012, max_sparse=6):
    """Fit new head packets on h_fit, choose on h_cal, and disclose any distortion fallback."""
    h,hc,ys,yq=(np.asarray(x,dtype=float) for x in (h_fit,h_cal,y_fit,y_cal))
    if (h.ndim!=2 or hc.ndim!=2 or h.shape[1]!=hc.shape[1] or ys.ndim not in (1,2)
        or yq.ndim not in (1,2) or len(h)!=len(ys) or len(hc)!=len(yq)
        or any(v.size==0 or not np.isfinite(v).all() for v in (h,hc,ys,yq))
        or not 0<validation_factor<=1 or epsilon<=0 or ridge<=0 or max_sparse<1):
        raise ValueError('Invalid held-out head inputs or budgets')
    ys=ys.reshape(len(h),-1);yq=yq.reshape(len(hc),-1)
    if ys.shape[1]!=yq.shape[1]:
        raise ValueError('The fitting and calibration outputs must refer to the same tasks')
    z=matched_sae_codes(h,params,topk);zq=matched_sae_codes(hc,params,topk)
    design=_rs_design(z,zq);heads=[];rows=[]
    for i in range(ys.shape[1]):
        options=_rs_candidates(design,ys[:,i],ridge,max_sparse)
        scale=_rs_variation(ys[:,i])
        errors=[float(np.sqrt(np.mean((_rs_predict(zq,m)-yq[:,i])**2))/scale) for m in options]
        eligible=[k for k,e in enumerate(errors) if e<=epsilon*validation_factor]
        pick=min(eligible,key=lambda k:(options[k]['bits'],errors[k])) if eligible else int(np.argmin(errors))
        m=options[pick]
        data,nbits=rate_sae_encode_head(z.shape[1],m['ids'],m['w'],m['b'])
        heads.append(data)
        rows.append(dict(bits=nbits,parents=len(m['ids']),passed=bool(eligible),
                         calibration_nrmse=errors[pick],target_scale=scale))
    return heads,dict(rows=rows,passes=sum(r['passed'] for r in rows),epsilon=epsilon,
                      validation_factor=validation_factor)


def apply_rate_sae_readout(params, h_new, heads, *, topk=8):
    """Evaluate frozen head packets; h_new is the only required input after deployment."""
    h=np.asarray(h_new,dtype=float)
    if h.ndim!=2 or h.shape[1]!=np.asarray(params['D']).shape[1] or not np.isfinite(h).all() or not heads:
        raise ValueError('Supply finite inputs with the fitted width and at least one packet')
    z=matched_sae_codes(h,params,topk)
    outputs=[]
    for data in heads:
        ids,w,b=rate_sae_decode_head(z.shape[1],data)
        outputs.append(z[:,ids]@np.asarray(w)+b)
    return np.column_stack(outputs)

# %% Signed pairs of rectified features
def bipolar_sae_from_basis(basis, width, topk):
    """Decode a square float32 basis into a signed-pair ReLU TopK SAE, with zero padding.

    The stored matrix B maps h to signed coordinates h B. The first d code
    coordinates retain their positive half and the next d retain the negative half.
    The decoder reverses that transformation using the inverse of the stored B.
    """
    import numpy as np
    b = np.asarray(basis, dtype=np.float32)
    if b.ndim != 2 or b.shape[0] == 0 or b.shape[0] != b.shape[1] or not np.isfinite(b).all():
        raise ValueError('The signed-pair encoder requires a finite square basis.')
    d = len(b)
    if width < 2*d or not d <= topk <= width:
        raise ValueError('A signed-pair SAE needs at least 2d slots and at least d active slots.')
    if np.linalg.cond(b.astype(float)) > 1e6:
        raise ValueError('Singular or poorly conditioned signed-pair basis.')
    encoder = np.zeros((width,d), dtype=np.float32)
    encoder[:d] = b.T
    encoder[d:2*d] = -b.T
    inverse = np.linalg.inv(b.astype(float)).T.astype(np.float32)
    decoder = np.zeros((d,width), dtype=np.float32)
    decoder[:,:d] = inverse
    decoder[:,d:2*d] = -inverse
    return dict(D=encoder, e=np.zeros(width,np.float32), P=decoder, d=np.zeros(d,np.float32))


def bipolar_rate_candidates(h_train, train_targets, *, width, topk, seed=0):
    """Fit optional same-width sign-paired candidates from observed task outputs.

    Returns candidate parameters and reconstructible encoder packet lengths. Given
    shared input and output shapes, the two-bit mode tags encode a generic
    float32 encoder, a paired identity, or a stored paired float32 basis.
    For an oblique task *weight* dictionary, B contains input projection
    directions; h @ B are the corresponding predictive features even when
    columns of B are not orthogonal.
    """
    import numpy as np
    x = np.asarray(h_train, dtype=float)
    y = np.asarray(train_targets, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not x.size or not y.size or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Supply finite aligned training activations and outputs.')
    d = x.shape[1]
    if width < 2*d or topk < d:
        return {}, {}
    if topk > width:
        raise ValueError('topk must not exceed width.')
    bases = {'identity': np.eye(d)}
    if np.linalg.matrix_rank(x-x.mean(0)) and np.any(np.std(y,axis=0)>1e-12):
        learned, _ = _cont_weight_dictionary(x, y, seed)
        bases.update(learned)
    models, costs = {}, {}
    for label,b in bases.items():
        name = 'bipolar_'+label
        models[name] = bipolar_sae_from_basis(b,width,topk)
        costs[name] = 2 if label=='identity' else 2+32*d*d
    return models,costs

# %% Direct training for the frozen native matrix
def _hard_prefix_codec_enabled():
    from threading import current_thread
    return getattr(current_thread(), '_dnf_hard_prefix_codec', False)


def _hard_prefix_codec_worker(worker):
    """Use the memory-bounded codec inside a stress job, including its nested readout fits."""
    from functools import wraps
    @wraps(worker)
    def run(*args, **kwargs):
        from threading import current_thread
        thread = current_thread()
        if _hard_prefix_codec_enabled():
            return worker(*args, **kwargs)
        thread._dnf_hard_prefix_codec = True
        try:
            return worker(*args, **kwargs)
        finally:
            del thread._dnf_hard_prefix_codec
    return run


def _matrix_large_prefixes(z,target,C,offset,mean_z,order,scales,epsilon):
    """Price the same float32 prefix packets one output row at a time.

    Full-batch materialization costs examples × slots × rows in memory in addition
    to the candidate coefficient matrices. Across prefixes, add each retained
    direction once. Zero coefficients produce identical candidate packets.
    """
    width=z.shape[1];m=len(C)
    ks=np.arange(width+1);cost_table=np.array([_nal_packet_bits(width,int(k)) for k in ks])
    errors=np.empty((width+1,m));costs=np.empty((width+1,m),int);offsets=np.empty((width+1,m),np.float32)
    for row in range(m):
        ordered=order[row]
        rounded=C[row,ordered].astype(np.float32)
        nonzero=rounded!=0
        prefix=np.r_[0,np.cumsum(nonzero)]
        ids=ordered[nonzero]
        kept=rounded[nonzero]
        # Match native float32 intercepts, including the roundoff of retained coefficients.
        residual=(C[row,ordered]-rounded.astype(float))*mean_z[ordered]
        remaining=np.r_[np.cumsum((C[row,ordered]*mean_z[ordered])[::-1])[::-1],0.]
        intercept=(offset[row]+remaining+np.r_[0.,np.cumsum(residual)]).astype(np.float32)
        offsets[:,row]=intercept
        if len(ids):
            predictions=np.cumsum(z[:,ids]*kept,axis=1)
            cuts=np.r_[0,np.flatnonzero(nonzero)+1]
            delta=predictions+(intercept[cuts[1:]][None,:]-target[:,row,None])
            mse=np.r_[np.mean((intercept[0]-target[:,row])**2),np.mean(delta*delta,axis=0)]
        else:
            mse=np.array([np.mean((intercept[0]-target[:,row])**2)])
        errors[:,row]=np.sqrt(mse[prefix])/scales[row]
        costs[:,row]=cost_table[prefix]
    choices=[]
    for budget in epsilon*np.array([1.,.90,.75,.55,.30,0.]):
        eligible=errors<=budget+1.e-12
        arg=np.argmin(np.where(eligible,costs+1.e-5*errors,np.inf),axis=0)
        choices.append(np.where(eligible.any(axis=0),arg,errors.argmin(axis=0)))
    choices.append(np.full(m,width))
    rank=np.argsort(order,axis=1);rows=np.arange(m)
    return [dict(coef=np.where(rank<k[:,None],C,0.).astype(np.float32),
                 bias=offsets[k,rows].copy(),bits=int(costs[k,rows].sum()))
            for k in np.unique(choices,axis=0)]


def _matrix_candidates(hidden, params, weights, bias, topk, scales, epsilon):
    """Build finite float32 encodings of the current W P on fitting rows.

    Each support is a prefix ranked by its RMS contribution to the dot product.
    We store the retained native coefficients and recalibrate only the intercept.
    """
    z = matched_sae_codes(hidden, params, topk)
    target = hidden @ weights.T + bias
    C = weights @ params['P']
    offset = weights @ params['d'] + bias
    mean_z = z.mean(axis=0)
    order = np.argsort(-abs(C)*z.std(axis=0),axis=1,kind='stable')
    if z.shape[1] >= 64 and _hard_prefix_codec_enabled():
        return _matrix_large_prefixes(z,target,C,offset,mean_z,order,scales,epsilon)
    rank = np.argsort(order,axis=1)
    width = z.shape[1]
    ks = np.arange(width+1)
    packets = np.where(rank[None,:,:] < ks[:,None,None], C[None,:,:], 0.).astype(np.float32)
    # Intercept is part of the transmitted packet, in original output units.
    offsets = (offset[None,:]+np.einsum('twi,i->tw', C[None,:,:]-packets, mean_z)).astype(np.float32)
    pred = (z @ packets.reshape(-1,width).T).reshape(len(z),width+1,len(C)) + offsets
    error = np.sqrt(np.mean((pred-target[:,None,:])**2,axis=0))/scales
    active = np.count_nonzero(packets,axis=2)
    cost = np.asarray([_nal_packet_bits(width,int(k)) for k in ks])[active]
    rows = np.arange(len(C))
    choices = []
    for budget in epsilon*np.array([1.,.90,.75,.55,.30,0.]):
        eligible = error <= budget+1e-12
        found = np.argmin(np.where(eligible,cost+1.e-5*error,np.inf),axis=0)
        # If the budget cannot be met, still offer the smallest observed-error row.
        which = np.where(eligible.any(axis=0),found,error.argmin(axis=0))
        choices.append(which)
    choices.append(np.full(len(C),width))
    out=[]
    for which in np.unique(choices,axis=0):
        msg=dict(coef=packets[which,rows].copy(),bias=offsets[which,rows].copy(),
                 bits=int(cost[which,rows].sum()))
        out.append(msg)
    return out


def _matrix_eval(hidden, params, weights, bias, topk, scales, recon_scale, decision, messages, epsilon):
    z = matched_sae_codes(hidden,params,topk)
    target = hidden@weights.T+bias
    y = decision(target) if decision is not None else None
    rec = float(np.sqrt(np.mean((z@params['P'].T+params['d']-hidden)**2))/recon_scale)
    out=[]
    for message in messages:
        pred=z@message['coef'].T+message['bias']
        errors = np.sqrt(np.mean((pred-target)**2,axis=0))/scales
        disagreements = 0
        if decision is not None:
            answer, expected = np.asarray(decision(pred)), np.asarray(y)
            if answer.shape != expected.shape or answer.ndim == 0 or len(answer) != len(hidden):
                raise ValueError('decision must produce one label or label vector per example')
            disagreements = int(np.any((answer != expected).reshape(len(hidden), -1), axis=1).sum())
        worst=float(errors.max())
        out.append(dict(bits=int(message['bits']),row_nrmse=errors.tolist(),worst=worst,reconstruction=rec,
                        disagreements=disagreements,rows=len(hidden),passed=bool(worst<=epsilon+1e-12 and disagreements==0)))
    return out


def _matrix_rank(metrics, epsilon):
    nbad=sum(x>epsilon+1e-12 for x in metrics['row_nrmse'])
    # First restore feasibility. Among eligible messages prefer shorter length, then lower error.
    return (not metrics['passed'], metrics['disagreements']+nbad,
            max(0.,metrics['worst']-epsilon),metrics['bits'],metrics['worst'])


def _matrix_turn(params, pair, angle):
    i,j=pair
    cs,sn=np.cos(angle),np.sin(angle)
    rot=np.array([[cs,sn],[-sn,cs]])
    trial={k:v.copy() for k,v in params.items()}
    trial['D'][[i,j]]=rot@params['D'][[i,j]]
    trial['e'][[i,j]]=rot@params['e'][[i,j]]
    trial['P'][:,[i,j]]=params['P'][:,[i,j]]@rot.T
    return trial


def train_native_rate_sae(h_train,h_valid,weights,bias,*,start,decision=None,topk=8,
                          epsilon=.25,reconstruction_factor=1.05,rounds=12,proposals=12,seed=0,calibration_factor=.8,
                          mode='rate'):
    """Direct search over an existing Top-K SAE using the encoded native C=W P.

    Returns a checkpoint and the frozen decoded affine packet for deployment.
    Search uses training inputs. Validation chooses among training checkpoints
    and their precomputed messages. No clause labels or test inputs are used.
    """
    h=np.asarray(h_train,dtype=float);v=np.asarray(h_valid,dtype=float)
    w=np.asarray(weights,dtype=float);b=np.asarray(bias,dtype=float)
    p={k:np.asarray(start[k],dtype=np.float32).copy() for k in ('D','e','P','d')}
    if mode not in ('rate','reconstruction') or epsilon<=0 or reconstruction_factor<1:
        raise ValueError('Set a positive tolerance, a reconstruction factor >= 1 and a valid mode.')
    if h.ndim!=2 or v.ndim!=2 or h.shape[1]!=v.shape[1] or min(len(h),len(v))<2:
        raise ValueError('Training and validation must be nonempty matrices of the same width.')
    if w.ndim!=2 or w.shape[1]!=h.shape[1] or b.shape!=(w.shape[0],):
        raise ValueError('Teacher row matrix and its bias must be in hidden-state units.')
    if not 0<calibration_factor<=1 or not all(np.all(np.isfinite(v)) for v in (h,v,w,b,*p.values())):
        raise ValueError('Use finite data and a calibration fraction between zero and one.')
    if p['e'].ndim!=1 or p['D'].shape!=(len(p['e']),h.shape[1]) or p['P'].shape!=(h.shape[1],len(p['e'])) or p['d'].shape!=(h.shape[1],):
        raise ValueError('Start parameters must match the input width.')
    budget=epsilon*calibration_factor
    width=len(p['e'])
    if len(w)==0 or width<2 or not 1<=topk<=width or rounds<0 or proposals<1:
        raise ValueError('Invalid code width, gate or search size.')
    scales=(h@w.T+b).std(axis=0)
    scales=np.where(scales>1.e-12,scales,1.)
    rec_scale=max(float(np.sqrt(np.var(h,axis=0).mean())),1.e-12)
    rng=np.random.default_rng(seed)
    def assess(params):
        packets=_matrix_candidates(h,params,w,b,topk,scales,budget)
        measures=_matrix_eval(h,params,w,b,topk,scales,rec_scale,decision,packets,budget)
        best=min(measures,key=lambda r:_matrix_rank(r,budget))
        return packets,best
    packets,initial=assess(p)
    checkpoint=[(p,packets)]
    rec_limit=initial['reconstruction']*reconstruction_factor
    def priority(measure):
        return _matrix_rank(measure,budget) if mode=='rate' else (measure['reconstruction'],)
    current=priority(initial)
    for _ in range(rounds):
        next_step=None
        z=matched_sae_codes(h,p,topk)
        candidates=np.flatnonzero(z.std(axis=0)>1.e-10)
        if len(candidates)<2:
            break
        cc=w@p['P']
        for trial_id in range(proposals):
            pair=rng.choice(candidates,2,replace=False)
            if trial_id%3:
                # This angle cancels one native coefficient before finite precision and gating.
                a,d=cc[rng.integers(len(cc)),pair]
                angle=((np.arctan2(d,a)+np.pi/4)%(np.pi/2))-np.pi/4
            else:
                angle=rng.uniform(-.55,.55)
            q=_matrix_turn(p,pair,angle)
            qm,score=assess(q)
            key=priority(score)
            if score['reconstruction']<=rec_limit+1.e-12 and key<current and (next_step is None or key<next_step[0]):
                next_step=(key,q,qm)
        if next_step is not None:
            current,p,packets=next_step
            checkpoint.append((p,packets))
    best=None
    initial_val=None
    for ci,(q,qm) in enumerate(checkpoint):
        measurements=_matrix_eval(v,q,w,b,topk,scales,rec_scale,decision,qm,budget)
        design=_matrix_eval(h,q,w,b,topk,scales,rec_scale,decision,qm,budget)
        if ci==0:initial_val=measurements[0]['reconstruction']
        if measurements[0]['reconstruction']>reconstruction_factor*initial_val+1.e-12:
            continue
        for msg,measure,fitted in zip(qm,measurements,design):
            # Each frozen message must satisfy both fitting and independent validation constraints.
            merged=dict(measure)
            merged['row_nrmse']=np.maximum(measure['row_nrmse'],fitted['row_nrmse']).tolist()
            merged['worst']=float(max(merged['row_nrmse']))
            merged['disagreements']+=fitted['disagreements']
            merged['passed']=measure['passed'] and fitted['passed']
            key=_matrix_rank(merged,budget)
            if mode=='reconstruction':key=(measure['reconstruction'],)+key
            if best is None or key<best[0]:best=(key,ci,q,msg,measure,merged['passed'])
    _,idx,chosen,packet,measure,passed=best
    heads = []
    total = 0
    for coefficients, intercept in zip(packet['coef'], packet['bias']):
        ids = np.flatnonzero(coefficients)
        data, size = rate_sae_encode_head(width, ids, coefficients[ids], intercept)
        heads.append(data)
        total += size
    if total != packet['bits']:
        raise RuntimeError('Matrix cost differs from its encoded representation')
    packet = dict(packet, heads=heads)
    return chosen,packet,dict(validation=measure,selected_checkpoint=idx,checkpoints=len(checkpoint),
                              normalizers=scales.tolist(),reconstruction_scale=rec_scale,calibration_factor=calibration_factor,
                              fit_and_validation_passed=bool(passed),
                              recipe_bits=sum(32*p[k].size for k in p),epsilon=epsilon)


def _native_matrix_teacher_states(blind_pack,private_pack,replica_pack,prior_results):
    bits,clauses,ex,maps,_=load_saved_dnf_state(blind_pack,private_pack,8)
    states=[('original',ex['h1'],maps['w'],np.column_stack([dnf_y(bits,[q]) for q in clauses]))]
    for name,bb,terms,h,e,m in matched_replica_teachers(replica_pack):
        states.append((name,h,m['w'],np.column_stack([dnf_y(bb,[q]) for q in terms])))
    with zipfile.ZipFile(prior_results) as z:cases=json.loads(z.read('trained_cnf.json'))['cases']
    for case in cases:
        w={k:np.asarray(v) for k,v in case['weights'].items()}
        bb,atoms,_=_tc_inputs(case['clauses'])
        h=np.maximum(1.5*bb.astype(float)@w['W1'].T+w['b1'],0)
        states.append((case['name'],h,w,atoms))
    return states


def _native_matrix_job(job):
    name,h,w,atoms,seed,rounds,proposals=job
    tr,va,te=np.split(np.random.default_rng(72111+seed).permutation(len(h)),[128,192])
    start=train_matched_input_sae(h[tr],seed+15581,steps=450)
    anchor=h[:,[int(np.argmax(np.var(h[tr],axis=0)))]]
    p,_=_nal_train_hidden(h[tr],h[va],anchor[tr],anchor[va],start,'sae',steps=180)
    def decision(t):return (np.maximum(t,0)@w['W3'].T + w['b3']).argmax(1)
    record={}
    for method,mode,count in [('warm','rate',0),('reconstruction','reconstruction',rounds),('rate','rate',rounds)]:
        q,msg,meta=train_native_rate_sae(h[tr],h[va],w['W2'],w['b2'],start=p,decision=decision,
                                        seed=seed+77151,mode=mode,rounds=count,proposals=proposals)
        def evaluate(ix):
            return _matrix_eval(h[ix],q,w['W2'],w['b2'],8,np.array(meta['normalizers']),meta['reconstruction_scale'],
                                decision,[msg],meta['epsilon'])[0]
        z=matched_sae_codes(h,q,8)
        record[method]=dict(fit=meta,test=evaluate(te),cube=evaluate(np.arange(len(h))),
                            alignment=float(_bc_alignment(z,atoms,tr,te)),
                            params={k:v.tolist() for k,v in q.items()},
                            head_packets_hex=[head.hex() for head in msg['heads']],decoded_C=msg['coef'].tolist(),decoded_bias=msg['bias'].tolist())
    return dict(teacher=name,replicate=seed,methods=record)


def run_native_matrix_rate(blind_pack,private_pack,replica_pack,prior_results,workers=1,repeats=6,rounds=12,proposals=12):
    states=_native_matrix_teacher_states(blind_pack,private_pack,replica_pack,prior_results)
    jobs=[(*s,100+i,rounds,proposals) for s in states for i in range(repeats)]
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        if workers>1:
            from multiprocessing import get_context,get_all_start_methods
            if 'fork' not in get_all_start_methods():raise ValueError('Use one worker on platforms without fork.')
            with get_context('fork').Pool(workers) as pool:rows=pool.map(_native_matrix_job,jobs)
        else:rows=list(map(_native_matrix_job,jobs))
    return dict(target='Frozen W2 preactivations and exactly the original final decisions',repeats=repeats,rounds=rounds,
                proposals=proposals,epsilon=.25,relative_reconstruction_guard=1.05,calibration_factor=.8,warm_start_steps=450,reconstruction_polish_steps=180,rows=rows)

# %% Exact signed dictionaries for a known matrix
def _native_basis_payload(basis, identity=False):
    """Two-bit family tag and, for a stored basis, row-major big-endian binary32 entries."""
    import numpy as np
    if identity:
        return bytes([64]),2
    raw=np.frombuffer(np.asarray(basis,dtype='>f4').tobytes(),np.uint8)
    message=np.zeros(len(raw)+1,np.uint8)
    message[0]=128
    message[:-1]|=raw>>2
    message[1:]|=raw<<6
    return message.tobytes(),2+8*len(raw)


def decode_native_basis(message, dim, width, topk):
    """Decode the signed identity (01) or stored signed basis (10), given the shapes."""
    import numpy as np
    wire=np.frombuffer(message,dtype=np.uint8)
    if not len(wire) or dim<1 or wire[-1]&63:
        raise ValueError('Invalid dimension or noncanonical padding for basis message.')
    tag=int(wire[0])>>6
    if tag==1 and len(wire)==1:
        basis=np.eye(dim,dtype=np.float32)
    elif tag==2 and len(wire)==1+4*dim*dim:
        raw=(wire[:-1]<<2) | (wire[1:]>>6)
        basis=np.frombuffer(raw.tobytes(),dtype='>f4').astype(np.float32).reshape(dim,dim)
    else:
        raise ValueError('Unexpected signed-basis tag or message length.')
    return bipolar_sae_from_basis(basis,width,topk)


def _native_basis_packet(coef,bias,encoder_message,encoder_bits):
    """Freeze all support, coefficient and intercept choices and re-read their bytes."""
    import numpy as np
    coef=np.asarray(coef,dtype=np.float32)
    bias=np.asarray(bias,dtype=np.float32)
    width=coef.shape[1]
    decoded=np.zeros_like(coef); intercept=np.empty_like(bias)
    heads=[];total=0
    for i,(row,b) in enumerate(zip(coef,bias)):
        idx=np.flatnonzero(row)
        msg,count=rate_sae_encode_head(width,idx,row[idx],b)
        ii,ww,bb=rate_sae_decode_head(width,msg)
        decoded[i,ii]=ww;intercept[i]=bb
        heads.append(msg);total+=count
    if not np.array_equal(coef,decoded) or not np.array_equal(bias,intercept):
        raise ArithmeticError('Native basis packet failed to round-trip.')
    return dict(coef=decoded,bias=intercept,heads=heads,bits=total,encoder_message=encoder_message,
                encoder_bits=encoder_bits)


def native_teacher_basis_sae(weights,bias,*,width=32,topk=8):
    """An exact real-arithmetic native-head control using the complete square, invertible teacher W.

    With B=W.T, the signed encoder sends h to the two halves of h @ B. Its decoder uses
    B inverse. In these coordinates the analytical C=W @ P is [I,-I,0]. Store the exact
    signs, even if multiplying W by a numerically stored inverse leaves small residuals.
    This candidate consumes every supplied W row. It is appropriate for the fixed-W
    task only. The signed-pair construction requires d<=topk and width>=2d.
    """
    import numpy as np
    w=np.asarray(weights,dtype=float);b=np.asarray(bias,dtype=float)
    if (w.ndim!=2 or not len(w) or w.shape[0]!=w.shape[1] or b.shape!=(len(w),)
        or not np.isfinite(w).all() or not np.isfinite(b).all()):
        raise ValueError('Provide a finite, square, invertible native weight matrix and its bias.')
    d=len(w)
    data,bits=_native_basis_payload(w.T)
    params=decode_native_basis(data,d,width,topk)
    co=np.zeros((d,width),dtype=np.float32)
    co[:,:d]=np.eye(d);co[:,d:2*d]=-np.eye(d)
    return params,_native_basis_packet(co,b,data,bits)


def native_identity_basis_sae(weights,bias,*,width=32,topk=8,nonnegative_domain=False):
    """Original input coordinates in a padded signed-pair SAE; nonnegative mode drops its silent half."""
    import numpy as np
    w=np.asarray(weights,dtype=float);b=np.asarray(bias,dtype=float)
    if (w.ndim!=2 or min(w.shape)<1 or b.shape!=(len(w),) or not np.isfinite(w).all()
        or not np.isfinite(b).all()):
        raise ValueError('Provide finite affine weights and a matching bias.')
    d=w.shape[1]
    data,bits=_native_basis_payload(None,True)
    params=decode_native_basis(data,d,width,topk)
    co=np.zeros((len(w),width),np.float32)
    co[:,:d]=w
    if not nonnegative_domain:
        co[:,d:2*d]=-w
    return params,_native_basis_packet(co,b,data,bits)


def _native_basis_ranked(htrain,hvalid,params,packet,w,b,topk,scales,rec_scale,decision,epsilon):
    """Evaluate identical ranked native-operator packets using training and calibration inputs."""
    import numpy as np
    proposals=_matrix_candidates(htrain,params,w,b,topk,scales,epsilon*.8)
    proposals.append(packet)
    on_train=_matrix_eval(htrain,params,w,b,topk,scales,rec_scale,decision,proposals,.8*epsilon)
    on_valid=_matrix_eval(hvalid,params,w,b,topk,scales,rec_scale,decision,proposals,.8*epsilon)
    def rank(i):
        a=on_train[i];v=on_valid[i]
        worst=np.maximum(a['row_nrmse'],v['row_nrmse'])
        disagreement=a['disagreements']+v['disagreements']
        return _matrix_rank(dict(row_nrmse=worst,worst=float(np.max(worst)),disagreements=disagreement,
                                 passed=a['passed'] and v['passed'],bits=proposals[i]['bits']),.8*epsilon)
    picked=proposals[min(range(len(proposals)),key=rank)]
    return _native_basis_packet(picked['coef'],picked['bias'],packet['encoder_message'],packet['encoder_bits'])


def _native_basis_selection(h,w,b,decision,atoms,tr,va,te,scales,rec_scale,epsilon,existing,identity,teacher,exact):
    """Select the four production candidates from frozen proposals on fitting/calibration inputs."""
    import numpy as np
    prior=existing['methods']
    warm={k:np.asarray(v,np.float32) for k,v in prior['warm']['params'].items()}
    p0,m0,_=train_native_rate_sae(h[tr],h[va],w,b,start=identity,decision=decision,topk=8,
                                  epsilon=epsilon,rounds=0)
    choices={'signed_identity':(p0,m0,2),'signed_native':(teacher,exact,exact['encoder_bits'])}
    for label,saved in [('warm','warm'),('native_rate','rate')]:
        item=prior[saved]
        params={k:np.asarray(v,np.float32) for k,v in item['params'].items()}
        raw_cost=2+32*sum(v.size for v in params.values())
        msg=_native_basis_packet(item['decoded_C'],item['decoded_bias'],b'',raw_cost)
        choices[label]=(params,msg,raw_cost)
    result={}
    for horizon in (1,128):
        params,msg,report=_select_native_simplicity(choices,h[tr],h[va],w,b,warm=warm,topk=8,
            epsilon=epsilon,reconstruction_factor=1.05,decision=decision,future_matrices=horizon)
        result[str(horizon)]=dict(report=report,
            test=_matrix_eval(h[te],params,w,b,8,scales,rec_scale,decision,[msg],epsilon)[0],
            cube=_matrix_eval(h,params,w,b,8,scales,rec_scale,decision,[msg],epsilon)[0],
            alignment=float(_bc_alignment(matched_sae_codes(h,params,8),atoms,tr,te)))
    return result


def run_native_basis_control(blind_pack,private_pack,replica_pack,prior_results,*,repeats=6,epsilon=.25,matrix_results=None):
    """Use the exact 42 teacher/input-split combinations of the fixed-W rotation study."""
    import numpy as np
    if repeats<1 or not np.isfinite(epsilon) or epsilon<=0:
        raise ValueError('Use at least one repeat and a finite positive distortion tolerance.')
    lookup=None
    if matrix_results is not None:
        if matrix_results['epsilon']!=epsilon or matrix_results['repeats']!=repeats:
            raise ValueError('Paired native matrix settings must match epsilon and repeat count.')
        lookup={(r['teacher'],r['replicate']):r for r in matrix_results['rows']}
    rows=[];topk=8;width=32
    for name,h,w,atoms in _native_matrix_teacher_states(blind_pack,private_pack,replica_pack,prior_results):
        h=np.asarray(h,float); ww=np.asarray(w['W2'],float);b=np.asarray(w['b2'],float);d=ww.shape[1]
        if np.any(h<0):
            raise ValueError('This control assumes a post-ReLU input layer.')
        def decision(t):return (np.maximum(t,0)@w['W3'].T + w['b3']).argmax(1)
        teacher,exact=native_teacher_basis_sae(ww,b,width=width,topk=topk)
        identity,identity_full=native_identity_basis_sae(ww,b,width=width,topk=topk)
        _,id_on_domain=native_identity_basis_sae(ww,b,width=width,topk=topk,nonnegative_domain=True)
        for seed in range(100,100+repeats):
            tr,va,te=np.split(np.random.default_rng(72111+seed).permutation(len(h)),[128,192])
            scales=(h[tr]@ww.T+b).std(0);scales=np.where(scales>1e-12,scales,1.)
            rec_scale=max(float(np.sqrt(np.var(h[tr],axis=0).mean())),1e-12)
            trials={'teacher_exact':(teacher,exact),'identity_exact':(identity,identity_full),
                    'identity_nonnegative':(identity,id_on_domain)}
            for label,p,q in [('identity_ranked',identity,id_on_domain),('teacher_ranked',teacher,exact)]:
                trials[label]=(p,_native_basis_ranked(h[tr],h[va],p,q,ww,b,topk,scales,rec_scale,decision,epsilon))
            methods={}
            for label,(p,msg) in trials.items():
                z=matched_sae_codes(h,p,topk)
                def ev(ix):return _matrix_eval(h[ix],p,ww,b,topk,scales,rec_scale,decision,[msg],epsilon)[0]
                cube=ev(np.arange(len(h)))
                methods[label]=dict(test=ev(te),cube=cube,alignment=float(_bc_alignment(z,atoms,tr,te)),
                    parents_per_row=np.count_nonzero(msg['coef'],axis=1).tolist(),
                    encoder_bits=msg['encoder_bits'],bits=msg['bits'],bundle_bits=msg['encoder_bits']+msg['bits'],
                    encoder_message_hex=msg['encoder_message'].hex(),head_packets_hex=[q.hex() for q in msg['heads']],
                    literal_WP_max_deviation=float(np.abs((ww@p['P'])-msg['coef']).max()))
            joint={} if lookup is None else _native_basis_selection(
                h,ww,b,decision,atoms,tr,va,te,scales,rec_scale,epsilon,lookup[(name,seed)],identity,teacher,exact)
            rows.append(dict(teacher=name,replicate=seed,production_selection=joint,rank=int(np.linalg.matrix_rank(ww)),
                dimension=d,condition_number=float(np.linalg.cond(ww)),methods=methods))
    summary={}
    for name in rows[0]['methods']:
        lines=[r['methods'][name] for r in rows]
        summary[name]=dict(cube_pass=sum(x['cube']['passed'] for x in lines),test_pass=sum(x['test']['passed'] for x in lines),
            cube_disagreements=sum(x['cube']['disagreements'] for x in lines),
            max_cube_analog_error=max(x['cube']['worst'] for x in lines),
            max_cube_reconstruction_nrmse=max(x['cube']['reconstruction'] for x in lines),
            mean_head_bits=float(np.mean([x['bits'] for x in lines])),mean_encoder_bits=float(np.mean([x['encoder_bits'] for x in lines])),
            mean_bundle_bits=float(np.mean([x['bundle_bits'] for x in lines])),mean_alignment=float(np.mean([x['alignment'] for x in lines])))
    selection={}
    if lookup is not None:
        from collections import Counter
        for horizon in ('1','128'):
            seq=[r['production_selection'][horizon] for r in rows]
            selected=[q['report']['selected_method'] for q in seq]
            plans=[q['report']['candidates'][name] for q,name in zip(seq,selected)]
            selection[horizon]=dict(selected=dict(Counter(selected)),cube_pass=sum(q['cube']['passed'] for q in seq),
                test_pass=sum(q['test']['passed'] for q in seq),mean_alignment=float(np.mean([q['alignment'] for q in seq])),
                mean_bits=float(np.mean([q['readout_bits'] for q in plans])),
                mean_amortized_bundle_bits=float(np.mean([q['amortized_total_bits'] for q in plans])))
    return dict(rows=rows,summary=summary,production_selection=selection,width=width,topk=topk,epsilon=epsilon,fit_calibration_test=[128,64,64],
                specification='All W2 rows are known. The signed teacher basis is an exact same-W algebraic control. New tasks are outside this benchmark. Generic raw32 affine rows encode even the unit coefficients. A two-bit tag plus d² binary32 values transmits a stored basis including its deterministic inverse-decoder recipe. The identity uses only the two-bit tag.')

# %% Choose a native dictionary under fidelity and storage constraints
def _select_native_simplicity(candidates,h_train,h_valid,weights,bias,*,warm,topk,epsilon,
                              reconstruction_factor,decision,future_matrices,calibration_factor=.8):
    """Select a native C packet under common warm reconstruction and joint W fidelity guards."""
    h,v,w,b=(np.asarray(a,dtype=float) for a in (h_train,h_valid,weights,bias))
    if not isinstance(future_matrices,(int,np.integer)) or future_matrices<1:
        raise ValueError('future_matrices must be a positive integer.')
    target=h@w.T+b
    scales=target.std(0);scales=np.where(scales>1e-12,scales,1.)
    rec_scale=max(float(np.sqrt(np.mean(np.var(h,axis=0)))),1e-12)
    budget=float(epsilon*calibration_factor)
    def reconstruction(x,p):
        rec=matched_sae_codes(x,p,topk)@p['P'].T+p['d']
        return float(np.sqrt(np.mean((rec-x)**2))/rec_scale)
    limits=[reconstruction_factor*reconstruction(x,warm) for x in (h,v)]
    table={}; priority={}; conditional={}
    for name,(p,msg,recipe) in candidates.items():
        fit,val=[_matrix_eval(x,p,w,b,topk,scales,rec_scale,decision,[msg],budget)[0] for x in (h,v)]
        row_errors=np.maximum(fit['row_nrmse'],val['row_nrmse'])
        rec_over=max(0.,fit['reconstruction']-limits[0]-1e-12,val['reconstruction']-limits[1]-1e-12)
        disagreements=fit['disagreements']+val['disagreements']
        failed_rows=int(np.sum(row_errors>budget+1e-12))
        feasible=not (rec_over or disagreements or failed_rows)
        bits=int(msg['bits'])
        total=bits+recipe/future_matrices
        record=dict(fit=fit,validation=val,passed=bool(feasible),recipe_bits=int(recipe),
                    readout_bits=bits,amortized_total_bits=float(total))
        table[name]=record
        fidelity=(not feasible,disagreements,failed_rows,max(0.,float(row_errors.max())-budget),rec_over)
        priority[name]=fidelity+(total,bits,float(row_errors.max()))
        conditional[name]=fidelity+(bits,float(row_errors.max()),total)
    selected=min(priority,key=priority.get)
    least=min(conditional,key=conditional.get)
    p,packet,_=candidates[selected]
    return p,packet,dict(selected_method=selected,passed=table[selected]['passed'],
                         lowest_conditional_method=least,lowest_conditional_bits=table[least]['readout_bits'],
                         fit_reconstruction_limit=limits[0],validation_reconstruction_limit=limits[1],
                         future_matrices=int(future_matrices),epsilon=epsilon,calibration_budget=budget,candidates=table)


def fit_native_simplicity_sae(h_train,h_valid,weights,bias,*,start=None,width=32,topk=8,seed=0,
                              epsilon=.25,future_matrices=1,reconstruction_factor=1.05,
                              decision=None,rounds=12,proposals=12,warm_steps=450):
    """Minimize measured cost of the given native W under fixed fidelity on fitting and calibration inputs.

    Returns SAE parameters, frozen C readout packet, and model-selection diagnostics.
    Two-bit family tags distinguish a full float32 SAE, implicit signed identity,
    and signed stored square basis. Each recipe suffices for encoding and reconstruction,
    without supplying W as side information. Header dimensions and Top-K are shared.
    """
    h=np.asarray(h_train,dtype=float)
    w=np.asarray(weights,dtype=float)
    if start is None:
        start=train_matched_input_sae(h,seed,width=width,topk=topk,steps=warm_steps)
    warm={k:np.asarray(start[k],dtype=np.float32) for k in ('D','e','P','d')}
    width,d=warm['D'].shape
    raw_bits=2+32*sum(x.size for x in warm.values())
    candidates={}
    def propose(name,p,count,recipe):
        fitted,msg,_=train_native_rate_sae(h,h_valid,w,bias,start=p,decision=decision,
                         topk=topk,epsilon=epsilon,reconstruction_factor=reconstruction_factor,
                         rounds=count,proposals=proposals,seed=seed)
        candidates[name]=(fitted,msg,recipe)
    propose('warm',warm,0,raw_bits)
    propose('native_rate',warm,rounds,raw_bits)
    if width>=2*d and topk>=d:
        propose('signed_identity',bipolar_sae_from_basis(np.eye(d),width,topk),0,2)
        if w.shape==(d,d) and np.isfinite(w).all() and np.linalg.cond(w)<1e5:
            fitted,msg=native_teacher_basis_sae(w,bias,width=width,topk=topk)
            candidates['signed_native']=(fitted,msg,msg['encoder_bits'])
    return _select_native_simplicity(candidates,h,h_valid,w,bias,warm=warm,topk=topk,epsilon=epsilon,
                 reconstruction_factor=reconstruction_factor,decision=decision,future_matrices=future_matrices)

# %% Transfer tests in the saved DNF and CNF teachers
def _rns_deployed_heads(h, params, target, fit, validation, test, epsilon):
    """Fit public deployment packets using calibration inputs, then score frozen packets."""
    import numpy as np
    heads, report=fit_rate_sae_readout(params,h[fit],target[fit],h[validation],target[validation],
                                      topk=8,epsilon=epsilon,ridge=.012,max_sparse=6)
    outputs=apply_rate_sae_readout(params,h,heads,topk=8)
    rows=[];predictions=[]
    for j,r in enumerate(report['rows']):
        trace=outputs[:,j]
        error=float(np.sqrt(np.mean((trace[test]-target[test,j])**2))/r['target_scale'])
        rows.append(dict(bits=r['bits'],parents=r['parents'],validation_nrmse=r['calibration_nrmse'],
                         test_nrmse=error,validation_pass=r['passed'],
                         test_pass=bool(r['passed'] and error<=epsilon)))
        predictions.append(trace if r['passed'] else None)
    return rows,predictions


def _rns_symbol_tasks(symbols, seed):
    """Draw training, validation and held-out tasks from frozen model-derived predicates."""
    from itertools import combinations
    import numpy as np
    rng=np.random.default_rng(seed)
    n=symbols.shape[1]
    if n<2:
        raise ValueError('At least two inferred symbols are needed for compound tasks.')
    pairs=list(combinations(range(n),2))
    # Reserve final pair identities first; for n=3, two train pairs ensure every
    # constituent is seen. The validation directions in that case share only training supports.
    for _ in range(100):
        rng.shuffle(pairs)
        if n==2:
            learn=val=future=pairs
        elif n==3:
            learn=pairs[:2];val=learn;future=pairs[2:]
        else:
            hold_count=max(1,len(pairs)//3)
            future=pairs[:hold_count]
            remain=pairs[hold_count:]
            cal_count=max(1,len(remain)//4)
            val=remain[:cal_count];learn=remain[cal_count:]
        if {i for pair in learn for i in pair}==set(range(n)):
            break
    else:raise RuntimeError('Training supports did not cover the inferred dictionary.')
    def sample(supports,count):
        weights=np.zeros((n,count))
        for j in range(count):
            pair=list(supports[j%len(supports)])
            w=rng.uniform(.5,1.5,len(pair))*rng.choice((-1,1),len(pair))
            weights[pair,j]=w/np.linalg.norm(w)
        return weights
    banks=[sample(s,k) for s,k in ((learn,18),(val,8),(future,12))]
    # No signed duplicate coefficient vector among train, validation and test tasks.
    for i in range(3):
        assert all(np.max(abs(banks[i].T@b))<1-1e-12 for b in banks[:i])
    if n>=3:
        assert not (set(future)&(set(learn)|set(val)))
    return [symbols@b for b in banks], dict(fit_pairs=learn,validation_pairs=val,test_pairs=future,
                                             coefficient_banks=[b.tolist() for b in banks],
                                             fresh_test_supports=n>=3,disjoint_all_supports=n>=4)


def _rns_scores(h,teacher_weights,truth,params,extra_tasks,fit,val,test,teacher_test,rec_budget,epsilon):
    """Audit blind heads after the encoder freezes, with identical scoring for every method."""
    import numpy as np
    z=matched_sae_codes(h,params,8)
    w=teacher_weights
    target=h@w['W2'].T+w['b2']
    joint=np.column_stack((target,extra_tasks))
    n_native=target.shape[1]
    rows=_nal_rate_rows(z,joint,fit,val,test)
    pred_all={}; group_records={}
    for eps in ('.1','.2','.3'):
        key='0'+eps
        points=[q[key] for q in rows]
        selected=points[:n_native]
        if all(q['weights'] is not None for q in selected):
            co=np.column_stack([q['weights'] for q in selected])
            bias=np.array([q['bias'] for q in selected])
            prediction=z@co+bias
            scale=np.maximum(target[fit].std(0),1e-8)
            delta=((prediction-target)/scale)**2
            labels=(np.maximum(prediction,0)@w['W3'].T+w['b3']).argmax(1)
            expected=(np.maximum(target,0)@w['W3'].T+w['b3']).argmax(1)
            worst_cube=np.sqrt(delta.mean(0)).max()
            cube_errors=int((labels!=expected).sum())
            pred_all[key]=dict(label_errors_cube=cube_errors,label_errors_test=int((labels[test]!=expected[test]).sum()),
                               worst_row_cube_nrmse=float(worst_cube),cube_layer_bits=int(sum(q['bits'] for q in selected)),
                               cube_pass=bool(cube_errors==0 and worst_cube<=float(eps)))
        else:
            pred_all[key]=dict(label_errors_cube=None,label_errors_test=None,worst_row_cube_nrmse=None,
                               cube_layer_bits=None,cube_pass=False)
    groups={'all_native':list(range(n_native)), 'held_native':list(teacher_test),
            'held_compound':list(range(n_native,len(rows)))}
    for group,ids in groups.items():
        group_records[group]=[{ep:{k:q[ep][k] for k in ('bits','k','val_nrmse','test_nrmse','test_pass')} for ep in ('0.1','0.2','0.3')}
                              for q in [rows[j] for j in ids]]
    deployed,preds=_rns_deployed_heads(h,params,joint,fit,val,test,epsilon)
    deployed_banks={name:[deployed[i] for i in ids] for name,ids in groups.items()}
    W_heads=preds[:n_native]
    if all(p is not None for p in W_heads):
        W_hat=np.column_stack(W_heads)
        scale=np.maximum(target[fit].std(0),1e-8)
        cube_max=float(np.sqrt(np.mean(((W_hat-target)/scale)**2,axis=0)).max())
        W_pred=(np.maximum(W_hat,0)@w['W3'].T+w['b3']).argmax(1)
        W_true=(np.maximum(target,0)@w['W3'].T+w['b3']).argmax(1)
        errors=int((W_pred!=W_true).sum())
        deployed_layer=dict(cube_pass=bool(errors==0 and cube_max<=epsilon),cube_label_errors=errors,
                            cube_worst_nrmse=cube_max,cube_bits=int(sum(v['bits'] for v in deployed[:n_native])))
    else: deployed_layer=dict(cube_pass=False,cube_label_errors=None,cube_worst_nrmse=None,cube_bits=None)
    mixed=affine_parent_path(z,joint,fit)
    denom=np.maximum(joint[fit].std(axis=0),1e-8)
    error_two=((mixed[2,test]-joint[test])/denom)**2
    rec_delta=(z@params['P'].T+params['d']-h)**2
    rec_scale=max(float(np.var(h[fit],axis=0).mean()),1e-12)
    rec_scores={name:float(np.sqrt(rec_delta[ix].mean()/rec_scale)) for name,ix in [('fit',fit),('validation',val),('test',test)]}
    assignment=_fit_clause_matches(_clause_correlation(z[fit],truth[fit]))
    base=_clause_correlation(z[fit],truth[fit]);actual=_clause_correlation(z[test],truth[test])
    correlations=[float(np.sign(base[m,j])*actual[m,j]) if m>=0 else 0. for j,m in enumerate(assignment)]
    wz=(z@params['P'].T+params['d'])@w['W2'].T+w['b2']
    ref_labels=(np.maximum(target,0)@w['W3'].T+w['b3']).argmax(1)
    curr_labels=(np.maximum(wz,0)@w['W3'].T+w['b3']).argmax(1)
    native_scale=np.maximum(target[fit].std(0),1e-8)
    return dict(recovery=float(np.mean(correlations)),per_clause=correlations,
                active_test=float((z[test]>0).sum(1).mean()),
                live_features_test=int((z[test]>0).any(0).sum()),
                reconstruction=rec_scores,reconstruction_test_pass=bool(rec_scores['test']<=rec_budget),
                reconstruction_budget=rec_budget,teacher_decoder_errors_cube=int(np.sum(ref_labels!=curr_labels)),
                teacher_decoder_worst_nrmse_cube=float(np.sqrt(np.mean(((wz-target)/native_scale)**2,axis=0)).max()),
                heads=group_records,whole_layer=pred_all,deployed_heads=deployed_banks,deployed_layer=deployed_layer,
                two_parent_rms={name:float(np.sqrt(np.mean(error_two[:,ix]))) if len(ix) else None for name,ix in groups.items()})


def _rns_native_trial(job):
    import numpy as np
    info,fold,init,steps,epsilon,split_base,warm_steps=job
    name,family,h,w,truth,bits,symbols,symbol_info=info
    h=np.array(h,dtype=float)
    split_seed=split_base+fold
    fit,val,test=np.split(np.random.default_rng(split_seed).permutation(len(h)),[128,192])
    y=h@w['W2'].T+w['b2']
    varying=np.flatnonzero(y[fit].std(0)>1e-8)
    ids=np.random.default_rng(73571).permutation(varying)
    # Rotate by the held-out block so successive folds test different W rows.
    order=np.roll(ids,-fold*max(1,len(ids)//4))
    n_hold=max(1,len(ids)//4)
    held=order[:n_hold];valid_tasks=order[n_hold:2*n_hold];fit_tasks=order[2*n_hold:]
    if len(fit_tasks)<1:
        raise ValueError('Native experiment needs >=3 varying teacher neurons.')
    banks={'native':(y[:,fit_tasks],y[:,valid_tasks],y[:,held])}
    compound=np.empty((len(h),0));schema={}
    if symbols is not None and symbols.shape[1]>=2:
        b,schema=_rns_symbol_tasks(symbols,92471+fold)
        banks['compound']=b
        compound=b[2]
    seed=(82457+(split_base-67033)*17+37*fold+init) % (2**32)
    start=train_matched_input_sae(h[fit],seed,width=32,topk=8,steps=warm_steps)
    warm=matched_sae_codes(h[val],start,8)@start['P'].T+start['d']
    base_rec=float(np.sqrt(np.mean((warm-h[val])**2)/max(np.var(h[fit],axis=0).mean(),1e-12)))
    cap=1.15*base_rec
    results={}
    states={'warm':start}
    fits=[('reconstruction','native','reconstruction')]
    for bank in banks:
        fits.extend([(bank+'_previous',bank,'previous'),(bank+'_rate',bank,'rate')])
    for name_method,bank,mode in fits:
        learn_tasks,calibration_tasks,_=banks[bank]
        if mode=='previous':
            p,meta=_nal_train_hidden(h[fit],h[fit],learn_tasks[fit],learn_tasks[fit],start,'rate',steps=steps)
        else:
            p,meta=train_rate_sae(h[fit],learn_tasks[fit],h[val],calibration_tasks[fit],calibration_tasks[val],
                                  start=start,seed=seed+241,topk=8,steps=steps,epsilon=epsilon,
                                  reconstruction_budget=cap,mode=mode)
        states[name_method]=p
        metrics=_rns_scores(h,w,truth,p,compound,fit,val,test,held,cap,epsilon)
        results[name_method]=dict(metrics=metrics,training=meta,parameters={k:v.tolist() for k,v in p.items()})
    warm_metrics=_rns_scores(h,w,truth,start,compound,fit,val,test,held,cap,epsilon)
    results['warm']=dict(metrics=warm_metrics,training=dict(mode='warm'),
                         parameters={k:v.tolist() for k,v in start.items()})
    selected={}
    for bank_name,(_,calibration,_) in banks.items():
        candidates={k:states[k] for k in ['reconstruction',bank_name+'_previous',bank_name+'_rate']}
        _,diagnostic=select_simplicity_sae(candidates,h[fit],h[val],calibration[fit],calibration[val],
                                          warm_start=start,topk=8,epsilon=epsilon,reconstruction_budget=cap,
                                          future_tasks=128,ridge=.012,max_sparse=6)
        selected[bank_name]=diagnostic
    return dict(teacher=name,family=family,fold=fold,initialization=init,initialization_seed=seed,split_seed=split_seed,
                fit_rows=fit.tolist(),calibration_rows=val.tolist(),test_rows=test.tolist(),
                native_train_tasks=fit_tasks.tolist(),native_calibration_tasks=valid_tasks.tolist(),native_test_tasks=held.tolist(),
                symbol_program=symbol_info,compound_task_design=schema,
                warm_reconstruction_nrmse=base_rec,validation_reconstruction_cap=cap,runs=results,selected=selected)


def summarize_native_rate_sae(records,epsilon=.2,production=False):
    """Paired metrics average all matched heads; count support coverage separately."""
    import numpy as np
    ep=str(float(epsilon))
    out=[]
    for bank,group in [('native','held_native'),('compound','held_compound')]:
        comparisons=[('reconstruction',bank+'_rate'),(bank+'_previous',bank+'_rate')]
        if production:
            comparisons+= [(m,'selected') for m in ('reconstruction',bank+'_previous',bank+'_rate','warm')]
        for ref,method in comparisons:
            for name in ['all']+list(dict.fromkeys(r['teacher'] for r in records)):
                selected=[r for r in records if (name=='all' or name==r['teacher']) and bank+'_rate' in r['runs']]
                if not selected: continue
                rows=[]
                for r in selected:
                    actual_method=r['selected'][bank]['selected_method'] if method=='selected' else method
                    a=r['runs'][ref]['metrics'];b=r['runs'][actual_method]['metrics']
                    if production:
                        packets=list(zip(a['deployed_heads'][group],b['deployed_heads'][group]))
                    else:
                        packets=[(l[ep],w[ep]) for l,w in zip(a['heads'][group],b['heads'][group])]
                    rows.append((r['teacher'],a,b,packets))
                def summarize_pairs(rs):
                    pp=[p for _,_,_,p in rs]
                    pairs=[p for group_pairs in pp for p in group_pairs]
                    common=[p for p in pairs if p[0]['test_pass'] and p[1]['test_pass']]
                    return dict(heads=len(pairs),baseline_pass=sum(p[0]['test_pass'] for p in pairs),
                                candidate_pass=sum(p[1]['test_pass'] for p in pairs),common_head_count=len(common),
                                baseline_bits=float(np.mean([p[0]['bits'] for p in common])) if common else None,
                                candidate_bits=float(np.mean([p[1]['bits'] for p in common])) if common else None)
                def metrics(side):
                    data=[q[side] for q in rows]
                    return dict(recovery=float(np.mean([v['recovery'] for v in data])),
                                two_parent_nrmse=float(np.mean([v['two_parent_rms'][group] for v in data])),
                                recon_test=float(np.mean([v['reconstruction']['test'] for v in data])),
                                recon_pass=sum(v['reconstruction_test_pass'] for v in data),
                                w_layer_pass=sum((v['deployed_layer'] if production else v['whole_layer'][ep])['cube_pass'] for v in data),
                                active=float(np.mean([v['active_test'] for v in data])))
                same_w=[q for q in rows if all((v['deployed_layer'] if production else v['whole_layer'][ep])['cube_pass'] for v in q[1:3])]
                same_reconstruction=[q for q in rows if q[1]['reconstruction_test_pass'] and q[2]['reconstruction_test_pass']]
                same=[q for q in same_w if q[1]['reconstruction_test_pass'] and q[2]['reconstruction_test_pass']]
                per_teacher=[]
                for teacher in sorted(set(q[0] for q in rows)):
                    sm=summarize_pairs([q for q in rows if q[0]==teacher])
                    if sm['common_head_count']:per_teacher.append(sm['candidate_bits']-sm['baseline_bits'])
                intervals=None
                if len(per_teacher)>1:
                    p=np.array(per_teacher)
                    sampled=np.random.default_rng(19073).choice(p,(5000,len(p)),replace=True).mean(1)
                    intervals=np.quantile(sampled,[.025,.975]).tolist()
                out.append(dict(teacher=name,bank=bank,baseline=ref,candidate=method,epsilon=epsilon,paired_dictionaries=len(rows),
                                baseline_summary=metrics(1),candidate_summary=metrics(2),
                                common_heads=summarize_pairs(rows),same_W=dict(pairs=len(same_w),**summarize_pairs(same_w)),
                                same_reconstruction=dict(pairs=len(same_reconstruction),**summarize_pairs(same_reconstruction)),
                                same_W_and_reconstruction=dict(pairs=len(same),**summarize_pairs(same)),
                                teacher_mean_paired_bit_difference=float(np.mean(per_teacher)) if per_teacher else None,
                                teacher_interval=intervals))
    return out


def run_native_rate_sae(blind_pack,private_pack,replica_pack,prior_results,workers=1,folds=4,starts=2,steps=72,epsilon=.2,split_base=67033,warm_steps=350):
    """Paired new SAE training on the original frozen DNF/CNF teachers and inferred compounds."""
    from pathlib import Path
    import json,zipfile,numpy as np
    from threadpoolctl import threadpool_limits
    if folds<1 or starts<1 or warm_steps<1 or steps<0 or split_base<0 or not np.isfinite(epsilon) or epsilon<=0:
        raise ValueError('Use positive finite distortion and valid training counts and seeds.')
    cases=[]
    def add(name,family,bits,clauses,h,w):
        truth=np.column_stack([dnf_y(bits,[term]) for term in clauses]) if family=='DNF' else _tc_inputs(clauses)[1]
        cases.append((name,family,np.asarray(h),{k:np.asarray(v,dtype=float) for k,v in w.items()},np.asarray(truth,dtype=float),np.asarray(bits)))
    bits,clauses,ex,maps,_=load_saved_dnf_state(blind_pack,private_pack,8)
    add('original','DNF',bits,clauses,ex['h1'],maps['w'])
    for name,b,cl,h,_,m in matched_replica_teachers(replica_pack):
        add(name,'DNF',b,cl,h,m['w'])
    with zipfile.ZipFile(Path(prior_results)) as z:
        cnfs=json.loads(z.read('trained_cnf.json'))['cases']
    for c in cnfs:
        w={k:np.asarray(v,dtype=float) for k,v in c['weights'].items()}
        b,_,_=_tc_inputs(c['clauses'])
        h=np.maximum(1.5*b.astype(float)@w['W1'].T+w['b1'],0)
        add(c['name'],'CNF',b,c['clauses'],h,w)
    jobs=[]
    for teacher in cases:
        name,family,h,w,truth,bits=teacher
        t=np.asarray(h,dtype=float)@w['W2'].T+w['b2']
        decisions=(np.maximum(t,0)@w['W3'].T+w['b3']).argmax(1)
        for fold in range(folds):
            seed=split_base+fold
            fit=np.random.default_rng(seed).permutation(len(h))[:128]
            # No clause labels, counts, or data from calibration/test assignments enter induction.
            symbol,info=_nal_discover_symbols(bits,decisions,fit,seed)
            info.pop('predictions',None)
            jobs.extend([((*teacher,symbol,info),fold,init,steps,epsilon,split_base,warm_steps) for init in range(starts)])
    with threadpool_limits(limits=1):
        if workers>1:
            from multiprocessing import get_context,get_all_start_methods
            if 'fork' not in get_all_start_methods():raise ValueError('Use workers=1 when fork is unavailable.')
            with get_context('fork').Pool(workers) as pool:records=pool.map(_rns_native_trial,jobs)
        else:
            records=[_rns_native_trial(j) for j in jobs]
    return dict(protocol=dict(epsilon=epsilon,fit_validation_test=[128,64,64],folds=folds,starts=starts,
                              steps=steps,topk=8,width=32,initial_sae_steps=warm_steps,split_seed_base=split_base,default_task_horizon=128,candidates=['warm','reconstruction','greedy','episodic'],
                              reconstruction_cap='1.15 times warm-start validation NRMSE, frozen before training',
                              primary_banks='Genuine W held rows, and separately fresh coefficient mixtures of teacher-inferred predicates. With >=3 predicates final pair supports are disjoint from training and validation. With two predicates only the coefficients differ.',
                              deployed_rates='Same raw32 OMP size <=6 plus full-live candidates, ridge .012, calibration tolerance epsilon, used by selector and all comparisons. Final unseen heads use new coefficients fitted after freeze. Exact storage round-trip verified.',
                              rates='Independent audit. Validation selection uses 0.8 times NRMSE tolerance on separate inputs. Final packet evaluated on fresh test inputs; common-head rates require both messages pass. Whole W checks all 256 decisions and every native row under validation-selected readouts.',
                              feature_prior='Symbolic branch constructs compound task labels from a finite local Boolean circuit fit to the teacher decisions on 128 training assignments. The native W branch uses activations and native neuron targets only.'),
                records=records,summary=summarize_native_rate_sae(records,epsilon if epsilon in (.1,.2,.3) else .2),
                production_summary=summarize_native_rate_sae(records,epsilon,production=True))

# %% Transfer tests on continuous signals and handwritten digits
def _rsg_factor_case(seed, regime):
    """Compound tasks on independent Gaussian or nonnegative sparse hidden factors."""
    from itertools import combinations
    import numpy as np
    rng=np.random.default_rng(seed)
    n=960
    d=8
    gaussian=rng.normal(size=(n,d))
    active=np.argsort(rng.uniform(size=(n,d)),axis=1)[:,:2]
    sparse=np.zeros((n,d))
    sparse[np.arange(n)[:,None],active]=rng.uniform(.2,2.,size=active.shape)
    latent=sparse if regime=='nonnegative_sparse' else gaussian
    obs=latent@_cont_haar(d,rng)
    rows=np.array_split(rng.permutation(n),[480,720])
    supports=list(combinations(range(d),2))
    rng.shuffle(supports)
    banks=np.split(np.arange(len(supports)),[16,21])
    wt_rng=np.random.default_rng(seed+17)
    dense_rng=np.random.default_rng(seed+19)
    cols=[]; names=[]; groups=[]
    for bank in banks:
        ids=[]
        for pair_id in bank:
            for repeat in range(3):
                weights=np.zeros(d)
                weights[list(supports[pair_id])]=wt_rng.uniform(.5,1.5,size=2)*wt_rng.choice([-1.,1.],size=2)
                dense=dense_rng.normal(size=d)
                if regime=='gaussian_dense':
                    weights=dense
                ids.append(len(cols));cols.append(weights/np.linalg.norm(weights))
                names.append(dict(support=None if regime=='gaussian_dense' else list(supports[pair_id]),draw=repeat))
        groups.append(np.array(ids,dtype=int))
    Y=latent@np.stack(cols,axis=1)
    return dict(name=regime,seed=seed,h=obs,y=Y,rows=rows,groups=groups,attributes=latent,
                details=dict(tasks=names,attribute='planted latent factors',
                             description='New two-factor supports across task partitions for sparse families. Gaussian dense and sparse tasks use identical observed inputs.'))


def _rsg_digit_case(network):
    """One-vs-one digit logits from distinct pairwise classifiers fitted on training rows."""
    from itertools import combinations
    import numpy as np
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression
    data=load_digits(); labels=data.target
    tr,va,te=network['groups']
    x=network['x']
    rng=np.random.default_rng(network['seed']+33097)
    pairs=list(combinations(range(10),2));rng.shuffle(pairs)
    heads=[];test_accuracy=[]
    for a,b in pairs:
        take=tr[(labels[tr]==a)|(labels[tr]==b)]
        clf=LogisticRegression(C=1.,tol=1e-8,max_iter=600).fit(x[take],labels[take]==b)
        target=clf.decision_function(x)
        heads.append(target)
        tt=te[(labels[te]==a)|(labels[te]==b)]
        test_accuracy.append(float(np.mean((target[tt]>=0)==(labels[tt]==b))))
    attr=np.column_stack([data.images[:,i:i+4,j:j+2].sum((1,2)) for i in (0,4) for j in (0,2,4,6)])
    return dict(name='digits_pairs',seed=network['seed'],h=x,y=np.stack(heads,axis=1),
                rows=network['groups'],groups=np.split(np.arange(45),[25,33]),attributes=attr,labels=labels,
                teacher={k:network[k] for k in ('teacher_weights','teacher_bias','tail','bias','baseline_logits')},
                details=dict(tasks=[list(t) for t in pairs],attribute='eight pixel-region ink masses',
                             pair_classifier_accuracies=test_accuracy,
                             original_classifier_accuracy=network['accuracy'],
                             description='25/8/12 disjoint digit pairs. The fixed eight-dimensional hidden layer and each pair classifier were learned only on the training partition.'))


def _rsg_native_mismatches(data, reconstruction, rows):
    import numpy as np
    t=data['teacher']
    pred=np.tanh(reconstruction@t['teacher_weights']+t['teacher_bias'])@t['tail']+t['bias']
    return int(np.sum(np.argmax(pred,axis=1)!=np.argmax(t['baseline_logits'][rows],axis=1)))


def _rsg_evaluate(data, params, topk, signed=False):
    """Validation-selected head packets under common thresholds; score fixed packets on untouched inputs."""
    import numpy as np
    h=data['h']; tr,va,te=data['rows']
    tasks=data['groups'][2]; targets=data['y'][:,tasks]
    z=matched_sae_codes(h,params,topk)
    variance=float(np.mean(np.var(h[tr],axis=0)))
    recon=z @ params['P'].T+params['d']
    rec=lambda ids: float(np.sqrt(np.mean((recon[ids]-h[ids])**2)/variance))
    score,per=_cont_identification(z,data['attributes'],va,te)
    # Exact support-at-most-two diagnostic, using training input/output pairs only.
    from itertools import combinations
    scaled=z-z[tr].mean(0); centered=targets-targets[tr].mean(0)
    pairs=np.array(list(combinations(range(z.shape[1]),2)))
    gram=scaled[tr].T@scaled[tr]
    cov=scaled[tr].T@centered[tr]
    blocks=gram[pairs[:,:,None],pairs[:,None,:]]
    betas=np.linalg.pinv(blocks,hermitian=True,rcond=1e-9)@cov[pairs]
    choice=(betas*cov[pairs]).sum(1).argmax(0)
    ids=np.arange(targets.shape[1])
    approx=np.einsum('nhk,hk->nh',scaled[te][:,pairs[choice]],betas[choice,:,ids])
    nrmse=np.sqrt(np.mean((approx-centered[te])**2,axis=0))/targets[tr].std(0)
    packets=_nal_rate_rows(z,targets,tr,va,te)
    for row,task in enumerate(tasks):
        for point in packets[row].values():
            w=point.pop('weights');b=point.pop('bias')
            if w is None or data['name']!='digits_pairs':
                continue
            estimate=z @ np.asarray(w)+b
            a,bb=data['details']['tasks'][task]
            test_pair=te[(data['labels'][te]==a)|(data['labels'][te]==bb)]
            for key,ix in [('sign_disagreement',te),('pair_sign_disagreement',test_pair)]:
                point[key]=float(np.mean((estimate[ix]>=0)!=(targets[ix,row]>=0)))
            point['strict_sign_pass']=bool(point['test_pass'] and point['sign_disagreement']==0.)
    heads,fit=fit_rate_sae_readout(params,h[tr],targets[tr],h[va],targets[va],topk=topk,epsilon=.20,validation_factor=.8)
    decoded=apply_rate_sae_readout(params,h[te],heads,topk=topk)
    for j,r in enumerate(fit['rows']):
        r['test_nrmse']=float(np.sqrt(np.mean((decoded[:,j]-targets[te,j])**2))/r['target_scale'])
        r['test_pass']=bool(r['passed'] and r['test_nrmse']<=.20)
    pair_alignment=None
    if signed:
        d=h.shape[1]
        pair_alignment=_cont_identification(z[:,:d]-z[:,d:2*d],data['attributes'],va,te)[0]
    native={key:_rsg_native_mismatches(data,recon[ids],ids) for key,ids in [('valid',va),('test',te)]} if 'teacher' in data else None
    return dict(native_decision_flips=native,signed_pair_alignment=pair_alignment,public_head_packets=fit['rows'],
                reconstruction_valid=rec(va),reconstruction_test=rec(te),alignment=score,
                per_attribute=per,two_parent_nrmse=nrmse.tolist(),live_coordinates=int(np.sum(np.any(z[te]>0,axis=0))),
                average_active=float(np.mean((z[te]>0).sum(1))),new_head_packets=packets)


def _rsg_one(data,steps):
    from threadpoolctl import threadpool_limits
    import numpy as np
    with threadpool_limits(limits=1):
        tr,va,te=data['rows']; train,select,test=data['groups']
        h=data['h']; y=data['y']
        assert len(np.unique(np.r_[tr,va,te]))==len(h)
        assert len(np.unique(np.r_[train,select,test]))==y.shape[1]
        start=train_matched_input_sae(h[tr],data['seed']+421,width=32,topk=8,steps=350)
        def native_guard(p):
            recon=matched_sae_codes(h[va],p,8)@p['P'].T+p['d']
            return _rsg_native_mismatches(data,recon,va)
        fidelity=native_guard if 'teacher' in data else None
        methods={}; models={}
        modes=['warm','reconstruction','dense','legacy_rate','rate']
        candidates,costs=bipolar_rate_candidates(h[tr],y[np.ix_(tr,train)],width=32,topk=8,seed=data['seed']+619)
        if data['name'].startswith('gaussian_'):
            # The initial matched warm reconstruction pilot missed many 20% tolerances.
            modes.extend(['dense_030','rate_030'])
        for name in modes+list(candidates):
            if name in candidates:
                par=candidates[name];meta={'encoder_bits':costs[name]}
            elif name=='warm':
                par=start;meta={}
            elif name=='legacy_rate':
                y_train=y[np.ix_(tr,train)]
                par,meta=_nal_train_hidden(h[tr],h[tr],y_train,y_train,start,'rate',steps=steps)
            else:
                par,meta=train_rate_sae(h[tr],y[np.ix_(tr,train)],h[va],y[np.ix_(tr,select)],y[np.ix_(va,select)],
                         start=start,seed=data['seed']+619,topk=8,steps=steps,epsilon=.30 if name.endswith('_030') else .20,
                         mode=name.split('_')[0],fidelity_check=fidelity)
            models[name]=par
            methods[name]=dict(metrics=_rsg_evaluate(data,par,8,name in candidates),training=meta,
                               frozen_dictionary={k:v.tolist() for k,v in par.items()})
        selection={}
        core=['warm','reconstruction','rate','legacy_rate']
        for label,allow in [('generic',core),('expanded',core+list(candidates))]:
            _,selection[label]=select_simplicity_sae({k:models[k] for k in allow},h[tr],h[va],
                    y[np.ix_(tr,select)],y[np.ix_(va,select)],warm_start=start,topk=8,epsilon=.2,
                    encoder_costs={k:costs[k] for k in allow if k in costs},
                    fidelity_check=fidelity)
        return dict(dataset=data['name'],seed=data['seed'],input_partitions=[len(a) for a in data['rows']],
                    task_ids=[a.tolist() for a in data['groups']],details=data['details'],methods=methods,selection=selection)


def _rsg_worker(job):
    return _rsg_one(*job)


def run_rate_sae_general(seeds=(7013,8011,9013,10067,11003,12011,13007),steps=72,workers=1):
    """Compare continuous and digit SAE representations on independently unseen inputs and task heads."""
    import multiprocessing as mp
    from threadpoolctl import threadpool_limits
    if steps<1 or workers<1 or not seeds:
        raise ValueError('Choose positive steps, workers and nonempty seeds.')
    with threadpool_limits(limits=1):
        cases=[_rsg_factor_case(s,r) for s in seeds for r in ('gaussian_sparse','gaussian_dense','nonnegative_sparse')]
        real=real_parent_cases(seeds=seeds,n_rotations=0)
        for sample in real:
            if sample['dataset']=='digits':
                cases.append(_rsg_digit_case(sample))
        jobs=[(case,steps) for case in cases]
        if workers>1:
            if 'fork' not in mp.get_all_start_methods():
                raise ValueError('Use workers=1 when fork is unavailable.')
            with mp.get_context('fork').Pool(workers) as pool:
                rows=pool.map(_rsg_worker,jobs)
        else:
            rows=[_rsg_worker(job) for job in jobs]
    return dict(protocol=dict(width=32,topk=8,epsilon=.2,steps=steps,seeds=list(seeds),warm_steps=350,
                confirmation_seeds=[s for s in seeds if s in (11003,12011,13007)],
                encoder_code='Two-bit family tag and float32 stored coordinates for generic (encoder+bias) or paired (d*d basis) models. Paired identity has only its tag. Horizon 128 future tasks.',
                guards='Digits requires zero teacher class changes on validation inputs after SAE decoding through the fixed original downstream network. All experiments require reconstruction NRMSE within 15% of warm.',
                primary_endpoint='Common full-OMP head packet lengths and qualification counts, separately scored on unseen tasks and unseen inputs. Cost per passing head is conditional on its passing.',
                external_heads='External evaluator fits normalized least-squares OMP supports of every live size using training rows. Calibrate cheapest float32 packet meeting 0.8 epsilon on validation rows; pass only if test NRMSE <= epsilon. No qualifying calibration head is an explicit failure.',
                public_heads='fit_rate_sae_readout fits ridge OMP sizes 0 to 6 plus full live support, with a common .012 ridge. Calibrate at 0.8 epsilon, evaluate its serialized packets against epsilon on test. Failed calibration fallback is a failure even if its test error passes.',
                alignment='Individual units use signed one-to-one validation matching to attributes and untouched test correlation. Paired alignment differences the two learned polarity units before matching. Digits region ink is a proxy.',
                support_and_cost='Code counts float32 coefficients and intercept, support count and subset index. Principal head metric excludes encoder overhead; total metric adds encoder bits per 128 future heads. A generic reconstruction decoder would be additional if sent to a separate user.',
                guard_factor=.8,sensitivity_thresholds=[.1,.2,.3],gaussian_secondary='Repeat dense and episodic fitting with a .30 error budget after warm feasibility pilot.',
                decoder_units='Raw32 coefficient and intercept in physical hidden-code units, plus combinatorial support. Signed scale calibrated for support selection.',
                validation='Distinct task bank chooses dictionaries with the public ridge candidate family at epsilon, using training-to-validation input prediction. Final test-head support choices use a 0.8 epsilon validation buffer; final errors are in units of training target SD.',
                controls='Warm SAE, matched training budget reconstruction and episodic dense readout, earlier fixed training-head rate SAE.'),experiments=rows)

# %% Train from an array archive or reproduce the benchmarks
RATE_SAE_SUITES = ('native-matrix', 'native-transfer', 'general')


def run_rate_sae_study(suite, output, blind_pack=None, private_pack=None, replica_pack=None,
                       prior_results=None, workers=1):
    """Train the dictionaries and write the held-out comparisons and model diagnostics."""
    import platform
    import tempfile
    from importlib.metadata import version
    if suite not in (*RATE_SAE_SUITES, 'all') or workers < 1:
        raise ValueError('Choose a listed suite and at least one worker.')
    selected = RATE_SAE_SUITES if suite == 'all' else (suite,)
    output = Path(output)
    packs = (blind_pack, private_pack, replica_pack, prior_results)
    if any(s.startswith('native-') for s in selected):
        if any(f is None or not Path(f).is_file() for f in packs):
            raise ValueError('Supply the original blind pack, private key, replica pack, and C_simplicity_results.zip.')
        if any(Path(f).resolve() == output.resolve() for f in packs):
            raise ValueError('Choose an output distinct from the four input archives.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as fp:
        temp = Path(fp.name)
    try:
        with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as archive:
            def save(name, obj):
                archive.writestr(name, json.dumps(obj, default=serial, allow_nan=False))
            save('protocol.json', dict(suites=selected, python=platform.python_version(),
                packages={p:version(p) for p in ('numpy','scipy','scikit-learn','threadpoolctl')},
                code='Binary32 affine packets including intercept, support size, combinatorial support rank and every coefficient. Bits exclude end padding.',
                primary='Compare readout lengths on jointly passing evaluations and disclose the coverage of each method.',
                native_matrix='Decision recovery is relative to the original teacher. All rows must also meet their own error budget.',
                generalization='The future-task simulations separate dictionary training, validation-task selection and unseen tasks.'))
            if 'native-matrix' in selected:
                matrix = run_native_matrix_rate(*packs, workers=workers)
                save('native_matrix.json', matrix)
                save('native_basis.json', run_native_basis_control(*packs, matrix_results=matrix))
            if 'native-transfer' in selected:
                save('native_transfer.json', run_native_rate_sae(*packs, workers=workers))
                save('native_transfer_sensitivity.json', run_native_rate_sae(*packs, workers=workers,folds=4,starts=1,
                     split_base=71603,warm_steps=600,steps=180))
            if 'general' in selected:
                save('transfer_controls.json', run_rate_sae_general(workers=workers))
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return output


def fit_rate_sae_file(data, output, **options):
    """Train on arrays in a NumPy archive and atomically save a portable float32 SAE."""
    import tempfile
    source, dest = Path(data), Path(output)
    if source.resolve()==dest.resolve():
        raise ValueError('Choose an output distinct from the input dataset.')
    names=('h_train','train_targets','h_valid','valid_targets_train','valid_targets_valid')
    with np.load(source,allow_pickle=False) as arrays:
        missing=[k for k in names if k not in arrays]
        if missing:
            raise ValueError('Missing input arrays: '+', '.join(missing))
        model, report=fit_simplicity_sae(*(arrays[k] for k in names),**options)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as fp:
        temp=Path(fp.name)
    try:
        with temp.open('wb') as fp:
            np.savez_compressed(fp, **model, topk=int(options.get('topk',8)),
                                diagnostics=json.dumps(report,default=serial,allow_nan=False))
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest

# %% Repeated tests of Boolean networks
def _ext_logic_formula(family, case, formula_seed):
    """Draw a signed irredundant DNF/CNF; each planted clause changes some outputs."""
    rng = np.random.default_rng(formula_seed)
    bits = ((np.arange(256)[:,None] >> np.arange(8)) & 1).astype(int)
    count = 2 + case % 4
    arities = [2 + ((case//4 + j) % 3 == 1) for j in range(count)]
    for _ in range(500):
        formula = []
        traces = []
        for size in arities:
            indices = np.sort(rng.choice(8, size, replace=False))
            signs = rng.integers(0,2,size=size)
            hits = bits[:,indices] == signs
            traces.append(hits.all(1) if family == 'DNF' else hits.any(1))
            formula.append([int(i+1) if v else -int(i+1) for i,v in zip(indices,signs)])
        atoms = np.column_stack(traces)
        targets = (atoms.any(1) if family=='DNF' else atoms.all(1)).astype(int)
        critical = atoms if family=='DNF' else ~atoms
        if np.all(np.any(critical & (critical.sum(1,keepdims=True)==1),axis=0)) and .12 <= targets.mean() <= .88:
            return bits,formula,atoms,targets
    raise RuntimeError('Could not draw a nonredundant diverse formula')


def _ext_logic_metrics(model, encoder_bits, h, targets, weights, atom_truth, ix, held, epsilon, uses):
    fit, valid, test = ix
    z=matched_sae_codes(h,model,8)
    heads, fit_record=fit_rate_sae_readout(model, h[fit], targets[fit], h[valid], targets[valid],
                                           topk=8,epsilon=epsilon,validation_factor=.8)
    preds=apply_rate_sae_readout(model,h,heads,topk=8)
    scores=[]
    for j,a in enumerate(fit_record['rows']):
        a=dict(a)
        a['test_nrmse']=float(np.sqrt(np.mean((preds[test,j]-targets[test,j])**2))/a['target_scale'])
        a['test_pass']=bool(a['passed'] and a['test_nrmse']<=epsilon)
        a['total_bits']=float(a['bits']+encoder_bits/uses)
        scores.append(a)
    def classify(t):return (np.maximum(t,0)@weights['W3'].T+weights['b3']).argmax(1)
    expected=classify(targets)
    pred_labels=classify(preds)
    rec=z@model['P'].T+model['d']
    decoded_decisions=classify(rec@weights['W2'].T+weights['b2'])
    saved_scales=np.array([s['target_scale'] for s in scores])
    full_error=np.sqrt(np.mean(((preds-targets)/saved_scales)**2,axis=0))
    return dict(alignment=float(_bc_alignment(z,atom_truth,fit,test)),
                held_heads=[scores[j] for j in held],all_heads=scores,encoder_bits=int(encoder_bits),
                decoder_decision_flips_cube=int(np.sum(decoded_decisions!=expected)),
                rec_test_nrmse=float(np.sqrt(np.mean((rec[test]-h[test])**2)/max(np.var(h[fit],axis=0).mean(),1e-12))),
                compressed_decision_flips_cube=int(np.sum(pred_labels!=expected)),
                compressed_decision_flips_test=int(np.sum(pred_labels[test]!=expected[test])),
                compressed_cube_max_nrmse=float(full_error.max()),
                compressed_cube_faithful=bool(all(x['passed'] for x in scores) and full_error.max()<=epsilon and np.array_equal(pred_labels,expected)))


def _ext_logic_case(job):
    family,case,base,folds,steps,warm_steps,epsilon,uses=job
    case_seed=int(base+case*131+(0 if family=='DNF' else 4801))
    bits,formula,atom_truth,y=_ext_logic_formula(family,case,case_seed)
    w,ex,teacher_seed,iterations=_tc_fit_network(1.5*bits,y,case_seed+152001)
    h,targets=ex['h1'],ex['u2']
    truth_accuracy=float(np.mean(ex['logits'].argmax(1)==y))
    if np.any(targets.std(0)<1e-8):
        raise RuntimeError('The predefined row holdouts require eight nonconstant teacher preactivations')
    ids=np.random.default_rng(case_seed+92351).permutation(8)
    cases=[]
    for fold in range(folds):
        fit,valid,test=np.split(np.random.default_rng(case_seed+41511+fold).permutation(len(h)),[128,192])
        held,cal,train=np.split(np.roll(ids,2*fold),[2,4])
        seed=case_seed+12377+fold
        warm=train_matched_input_sae(h[fit],seed,width=32,topk=8,steps=warm_steps)
        hh=h[fit];hv=h[valid];yy=targets[np.ix_(fit,train)]
        ct=targets[np.ix_(fit,cal)];cv=targets[np.ix_(valid,cal)]
        fitted,report=fit_simplicity_sae(hh,yy,hv,ct,cv,start=warm,seed=seed,topk=8,steps=steps,
                                         epsilon=epsilon,future_tasks=uses)
        recon,_=train_rate_sae(hh,yy,hv,ct,cv,start=warm,seed=seed,topk=8,steps=steps,
                               epsilon=epsilon,future_tasks=uses,mode='reconstruction')
        identity=bipolar_sae_from_basis(np.eye(h.shape[1]),32,8)
        choices={'reconstruction':(recon,report['candidates']['reconstruction']['encoder_bits']),
                 'identity':(identity,2),'selected':(fitted,report['selected_validation']['encoder_bits'])}
        metrics={}
        for name,(p,price) in choices.items():
            metrics[name]=_ext_logic_metrics(p,price,h,targets,w,atom_truth,(fit,valid,test),held,epsilon,uses)
        cases.append(dict(fold=fold,fit_seed=seed,inputs=[a.tolist() for a in (fit,valid,test)],
                          task_split=[a.tolist() for a in (train,cal,held)], selected_method=report['selected_method'],
                          selected_valid=report['selected_validation'],methods=metrics))
    return dict(family=family,case=int(case),formula_seed=case_seed,signed_one_based_literals=formula,
                teacher_seed=int(teacher_seed),teacher_iterations=int(iterations),teacher_cube_accuracy=truth_accuracy,
                teacher_weights={k:v.tolist() for k,v in w.items()},positive_fraction=float(y.mean()),folds=cases)


def run_extended_logic(cases_per_family=12,folds=4,steps=72,warm_steps=350,epsilon=.2,future_tasks=128,
                       seed=48017,workers=1):
    """Fresh learned teachers with unseen native W rows and disjoint SAE fit/calibration/test inputs."""
    from threadpoolctl import threadpool_limits
    import multiprocessing as mp
    if cases_per_family<1 or not 1<=folds<=4 or steps<1 or warm_steps<1 or epsilon<=0 or future_tasks<1 or workers<1:
        raise ValueError('Require positive fit/count/budget settings and at most four native-row folds.')
    jobs=[(f,i,seed,folds,steps,warm_steps,epsilon,future_tasks)
          for f in ('DNF','CNF') for i in range(cases_per_family)]
    with threadpool_limits(limits=1):
        if workers>1:
            if 'fork' not in mp.get_all_start_methods():
                raise ValueError('Use workers=1 when fork is unavailable.')
            with mp.get_context('fork').Pool(workers) as pool:
                data=pool.map(_ext_logic_case,jobs,chunksize=1)
        else:
            data=list(map(_ext_logic_case,jobs))
    result=dict(protocol=dict(cases_per_family=cases_per_family,folds=folds,seed=seed,epsilon=epsilon,
                    future_tasks=future_tasks,steps=steps,warm_steps=warm_steps,width=32,topk=8,
                    task_split=[4,2,2],input_split=[128,64,64],readout_calibration_factor=.8,
                    target='Held-out native W2 preactivation, with binary32 weights and intercept in physical units.',
                    teacher='Eight-input, two hidden layers of eight ReLUs. The teacher is trained to reproduce the specification on all 256 inputs. All SAE splits are subsequent and separate.',
                    formula='Random signed irredundant 2–5-clause formulas, 2–3 literals per clause. Literal number is one-based and negative means logical negation.',
                    selection='Full production fit with eight generic or signed-pair candidates. No final labels, oracle clauses, or held-out W2 targets enter dictionary learning.',
                    semantics='One-to-one signed Pearson assignment matched on fitting inputs after training, scored on held-out inputs.',
                    rates='Charge 1/128 encoder bits per deployed readout by default. Test passing requires calibration under .8*epsilon and test at epsilon. Report coverage and costs on jointly passing heads.',
                    unit='The independent replication unit is a formula with its independently trained teacher. Four folds rotate all eight W2 rows through the disjoint final test bank.'),
                cases=data)
    result['summary']=summarize_extended_logic(result)
    return result


def summarize_extended_logic(result):
    """Compute paired common-head costs and per-teacher values with explicit coverage."""
    from collections import Counter
    points=[]
    for teacher in result['cases']:
        for baseline in ('identity','reconstruction'):
            paired=[]; counts=[0,0]; assignments=[[],[]]; whole=[0,0]; through=[0,0]; strict=[]
            for fold in teacher['folds']:
                m0,m1=[fold['methods'][m] for m in (baseline,'selected')]
                for j,m in enumerate((m0,m1)):
                    counts[j]+=sum(v['test_pass'] for v in m['held_heads'])
                    assignments[j].append(m['alignment'])
                    whole[j]+=m['compressed_cube_faithful']
                    through[j]+=m['decoder_decision_flips_cube']==0
                for x,y in zip(m0['held_heads'],m1['held_heads']):
                    if x['test_pass'] and y['test_pass']:
                        paired.append((x['total_bits'],y['total_bits']))
                        if m0['compressed_cube_faithful'] and m1['compressed_cube_faithful']:
                            strict.append((x['total_bits'],y['total_bits']))
            total=sum(len(f['methods'][baseline]['held_heads']) for f in teacher['folds'])
            avg=lambda data: np.mean(data,axis=0).tolist() if data else [None,None]
            points.append(dict(family=teacher['family'],case=teacher['case'],baseline=baseline,
                selected_counts=dict(Counter(f['selected_method'] for f in teacher['folds'])),
                baseline_passing=counts[0],selected_passing=counts[1],common=len(paired),heads=total,
                mean_bits=avg(paired),alignment=[float(np.mean(v)) for v in assignments],
                strict_common=len(strict),strict_mean_bits=avg(strict),cube_pass_folds=whole,
                decoder_exact_folds=through,fold_count=len(teacher['folds'])))
    aggregate=[]
    for family in ('DNF','CNF'):
        for baseline in ('identity','reconstruction'):
            cases=[x for x in points if x['family']==family and x['baseline']==baseline]
            use=[x for x in cases if x['common']]
            strict=[x for x in cases if x['strict_common']]
            sels=Counter()
            for r in cases:sels.update(r['selected_counts'])
            values=np.array([x['alignment'] for x in cases])
            bitavg=(np.average([x['mean_bits'] for x in use],weights=[x['common'] for x in use],axis=0).tolist()
                    if use else [None,None])
            strictavg=(np.average([x['strict_mean_bits'] for x in strict],weights=[x['strict_common'] for x in strict],axis=0).tolist()
                       if strict else [None,None])
            aggregate.append(dict(family=family,baseline=baseline,common=sum(x['common'] for x in cases),
                 total=sum(x['heads'] for x in cases),baseline_passing=sum(x['baseline_passing'] for x in cases),
                 selected_passing=sum(x['selected_passing'] for x in cases),mean_common_bits=bitavg,
                 overall_alignment=values.mean(0).tolist(),selected_counts=dict(sels),
                 mean_teacher_aligned_delta=float(np.mean(values[:,1]-values[:,0])),
                 common_teacher_count=len(use),folds=sum(x['fold_count'] for x in cases),
                 strict_common=sum(x['strict_common'] for x in cases),strict_common_bits=strictavg,
                 cube_pass_folds=np.sum([x['cube_pass_folds'] for x in cases],axis=0).tolist(),
                 decoder_exact_folds=np.sum([x['decoder_exact_folds'] for x in cases],axis=0).tolist()))
    return dict(teachers=points,aggregate=aggregate)

# %% Held-out factor combinations
def _ef_factor_bank(seed, fan_in, donor_draws):
    """Matched hidden inputs across task densities. The learner gets only h and donor outputs."""
    from itertools import combinations
    d = 8
    inputs_rng = np.random.default_rng(np.random.SeedSequence([seed, 9137]))
    factors = inputs_rng.normal(size=(960, d))
    rotation = _cont_haar(d, inputs_rng)
    observations = factors @ rotation
    task_rng = np.random.default_rng(np.random.SeedSequence([seed, 1923, fan_in]))
    if fan_in == d:
        supports = np.tile(np.arange(d), (28, 1))
    else:
        possible = np.array(list(combinations(range(d), fan_in)))
        if len(possible) < 28:
            raise ValueError('Need 28 distinct supports or a dense control.')
        supports = possible[task_rng.permutation(len(possible))[:28]]
    # Share magnitudes/signs law at every fan-in, including the isotropic dense null.
    supports = np.repeat(supports, 3, axis=0)
    loadings = np.zeros((84, d))
    weights = task_rng.normal(size=supports.shape)
    loadings[np.arange(len(supports))[:, None], supports] = weights / np.linalg.norm(weights, axis=1, keepdims=True)
    if donor_draws>3:
        extra_supports=np.repeat(supports[:48:3],donor_draws-3,axis=0)
        extra=np.zeros((len(extra_supports),d))
        more=task_rng.normal(size=extra_supports.shape)
        extra[np.arange(len(extra_supports))[:,None],extra_supports]=more/np.linalg.norm(more,axis=1,keepdims=True)
        loadings=np.vstack((loadings[:48],extra,loadings[48:]))
    return observations, factors, loadings


def _ef_factor_measure(params, label, encoder_bits, h, factors, new_y, epsilon, wide_cap=16):
    hs, hv, ht = np.split(h, [480, 720])
    ys, yv, yt = np.split(new_y, [480, 720])
    code = matched_sae_codes(h, params, 8)
    validation, test = np.arange(480,720),np.arange(720,960)
    alignment = _cont_identification(code, factors, validation, test)[0]
    pair_alignment = None
    if label.startswith('bipolar_'):
        d = h.shape[1]
        pair_alignment = _cont_identification(code[:,:d]-code[:,d:2*d], factors, validation, test)[0]
    rec = code[test] @ params['P'].T + params['d']
    result = dict(label=label, encoder_bits=int(encoder_bits), feature_r=float(alignment),
                  paired_feature_r=pair_alignment, reconstruction_nrmse=float(
                      np.sqrt(np.mean((rec-ht)**2) / np.mean(hs.var(axis=0)))), head_families={})
    for name, cap in [('public',6),('extended_support',wide_cap)]:
        packets, info = fit_rate_sae_readout(params, hs, ys, hv, yv, topk=8, epsilon=epsilon,
                                             validation_factor=.8, max_sparse=cap)
        prediction = apply_rate_sae_readout(params, ht, packets, topk=8)
        observations = []
        for j, (row, packet) in enumerate(zip(info['rows'], packets)):
            error = float(np.sqrt(np.mean((prediction[:,j]-yt[:,j])**2)) / row['target_scale'])
            observations.append(dict(bits=row['bits'], parents=row['parents'], test_nrmse=error,
                    passed=bool(row['passed'] and error<=epsilon), calibration_nrmse=row['calibration_nrmse'],
                    packet_hex=packet.hex()))
        result['head_families'][name] = observations
    return result


def _ef_factor_job(job):
    seed, fan_in, steps, epsilon, future_tasks, donor_draws = job
    h, factors, weights = _ef_factor_bank(seed,fan_in,donor_draws)
    y = factors @ weights.T
    # Same input split, initialization and warm dictionary in every fan-in for this seed.
    hs,hv = h[:480], h[480:720]
    ntrain=16*donor_draws
    validation=slice(ntrain,ntrain+15)
    yt,vs,vq = y[:480,:ntrain], y[:480,validation], y[480:720,validation]
    start = train_matched_input_sae(hs, seed=seed, width=32,topk=8,steps=350)
    fitted, report = fit_simplicity_sae(hs,yt,hv,vs,vq,start=start,seed=seed,
            steps=steps,epsilon=epsilon,future_tasks=future_tasks)
    recon,_ = train_rate_sae(hs,yt,hv,vs,vq,start=start,seed=seed,mode='reconstruction',
                             steps=steps,epsilon=epsilon,future_tasks=future_tasks)
    identity = bipolar_sae_from_basis(np.eye(8),32,8)
    chosen = report['selected_method']
    variants = {'selected':(fitted,chosen,report['selected_validation']['encoder_bits']),
                'identity':(identity,'bipolar_identity',2),
                'reconstruction':(recon,'reconstruction',2+32*(recon['D'].size+recon['e'].size))}
    methods = {name:_ef_factor_measure(p,label,bits,h,factors,y[:,ntrain+15:],epsilon)
               for name,(p,label,bits) in variants.items()}
    return dict(fan_in=int(fan_in),seed=int(seed),training_tasks=int(ntrain),selected_method=chosen,methods=methods,
                target_coefficients=weights.tolist(),selection_validation=report['candidates'])


def run_extended_factors(seeds=(41011,41227,41413,41603,41801,41983,42101,42307),
                         fan_ins=(2,3,4,6,8), *, steps=72,epsilon=.2,future_tasks=128,workers=1, donor_draws=3):
    """Test factor recovery and head cost as the intrinsic number of factors per future task varies."""
    from threadpoolctl import threadpool_limits
    from multiprocessing import get_context,get_all_start_methods
    if (not seeds or len(set(seeds))!=len(seeds) or not fan_ins or len(set(fan_ins))!=len(fan_ins)
            or not set(fan_ins)<=set((2,3,4,5,6,8)) or steps<1 or epsilon<=0 or future_tasks<1 or workers<1 or not isinstance(donor_draws,int) or donor_draws<3):
        raise ValueError('Use distinct seeds, permitted fan-ins and positive budgets.')
    jobs=[(seed,fan_in,steps,epsilon,future_tasks,donor_draws) for seed in seeds for fan_in in fan_ins]
    with threadpool_limits(limits=1):
        if workers>1:
            if 'fork' not in get_all_start_methods():
                raise ValueError('Use workers=1 when fork is unavailable.')
            with get_context('fork').Pool(workers) as pool:
                rows=pool.map(_ef_factor_job,jobs)
        else:
            rows=list(map(_ef_factor_job,jobs))
    return dict(protocol=dict(seeds=list(seeds),fan_ins=list(fan_ins),steps=steps,epsilon=epsilon,
            future_tasks=future_tasks,n_factors=8,width=32,topk=8,warm_steps=350,
            input_split=[480,240,240],task_split=[16*donor_draws,15,21],support_split=[16,5,7],
            assignment='Signed one-to-one validation feature matching followed by test correlations. Paired r uses z+ minus z- only for declared bipolar architectures.',
            generation='Independent N(0,1) latent factors, seed-specific Haar input mixing; identical inputs and initializations across fan-ins. Each task has iid Gaussian coefficients on a uniformly chosen support, normalized to unit length. Three independent tasks per validation and test support; donor draws per support specified in task_split. Training, validation and test supports are disjoint up to fan-in six; dense directions are independent with necessarily identical full support.',
            evaluation='Dictionary frozen after independent validation tasks. Fit new raw32 heads on support examples, calibrate at .8 epsilon, evaluate on test examples against epsilon. Public cap is 6 plus full live head fallback. Extended support gets up to 16 plus full using unchanged learned dictionaries. Bits/head include encoder bits/future_tasks. Cost comparisons restrict to common passing heads.',
            supervision='Only compound task responses and mixed observations enter training. Ground truth factors and supports are reserved for generation and post-training evaluation.',
            controls='Matched reconstruction proposal and signed identity under common width, Top-K, packet format and tolerance.'),
            records=rows)


def summarize_extended_factors(result, baseline='identity', head_family='public'):
    """Paired mean per rotation, counting success only when both tested readouts meet fidelity."""
    rows=[]
    horizon=result['protocol']['future_tasks']
    for trial in result['records']:
        fitted,other=(trial['methods'][key] for key in ('selected',baseline))
        first,second=(m['head_families'][head_family] for m in (fitted,other))
        matched=[(x,y) for x,y in zip(first,second) if x['passed'] and y['passed']]
        a,b = [float(np.mean([m[i]['bits'] for m in matched]))+model['encoder_bits']/horizon
               if matched else None for i,model in enumerate((fitted,other))]
        pa,pb=fitted['paired_feature_r'],other['paired_feature_r']
        rows.append(dict(fan_in=trial['fan_in'],seed=trial['seed'],baseline=baseline,head_family=head_family,
                selected_method=trial['selected_method'],heads=len(first),fits_pass=sum(p['passed'] for p in first),
                baseline_pass=sum(p['passed'] for p in second),common_pass=len(matched),fitted_bits=a,baseline_bits=b,
                conditional_bits_saved=None if not matched else b-a,feature_r=fitted['feature_r'],baseline_r=other['feature_r'],
                paired_r=pa,baseline_paired_r=pb))
    return rows

# %% Held-out measurements in real data
def _ext_real_measurements(dataset):
    """Return observed channels, distinct measured task columns and post-fit reference attributes."""
    import numpy as np
    from sklearn.datasets import load_breast_cancer, load_sample_image

    if dataset == 'breast_cancer':
        source = load_breast_cancer()
        observed = [0, 1, 4, 5, 6, 7, 8, 9]
        audit = [2, 3, 10, 14]
        columns = [i for i in range(10, 30) if i not in audit]
        return dict(x=source.data[:, observed], y=source.data[:, columns], audit=source.data[:, audit],
                    groups=np.arange(len(source.data)), labels=source.target,
                    inputs=source.feature_names[observed].tolist(), tasks=source.feature_names[columns].tolist(),
                    attributes=source.feature_names[audit].tolist())
    if dataset not in ('photo_china', 'photo_flower'):
        raise ValueError('Unrecognized measurement dataset')
    picture = load_sample_image(dataset[6:]+'.jpg')
    image = (picture.astype(float) @ np.array([.299, .587, .114])) / 255.
    height, width = (length // 64 for length in image.shape)
    # Each 64x64 tile contains sixteen disjoint 16x16 examples. Split whole tiles.
    tiles = image[:64*height, :64*width].reshape(height,64,width,64).transpose(0,2,1,3)
    patches = tiles.reshape(-1,4,16,4,16).transpose(0,1,3,2,4).reshape(-1,16,16)
    # Each location is the mean of a disjoint 2x2 block, no input pixel contributes to any target.
    cells = patches.reshape(-1,8,2,8,2).mean(axis=(2,4)).reshape(-1,64)
    observed = [1, 5, 19, 23, 32, 36, 50, 54]
    cols = [i for i in range(64) if i not in observed]
    def location(i):
        return 'row%d_col%d' % (i//8,i%8)
    audit = np.column_stack((patches.mean((1,2)), patches[:,:,:8].mean((1,2))-patches[:,:,8:].mean((1,2)),
                             patches[:,:8,:].mean((1,2))-patches[:,8:,:].mean((1,2)), patches.std((1,2))))
    return dict(x=cells[:,observed], y=cells[:,cols], audit=audit, labels=None,
                groups=np.repeat(np.arange(len(tiles)*width),16), inputs=[location(i) for i in observed],
                tasks=[location(i) for i in cols], attributes=['mean brightness','left-right brightness',
                                                               'top-bottom brightness','local contrast'])


def _ext_real_trial(job):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    dataset,seed,tolerances,steps,rotate = job
    data = _ext_real_measurements(dataset)
    groups = data['groups']
    rng = np.random.default_rng(seed)
    unique = rng.permutation(np.unique(groups))
    trg,vag,teg = np.split(unique,[len(unique)//2,3*len(unique)//4])
    tr,va,te = [np.flatnonzero(np.isin(groups,ids)) for ids in (trg,vag,teg)]
    y = data['y']
    a,b,c = np.split(rng.permutation(y.shape[1]),[y.shape[1]//2,3*y.shape[1]//4])
    x = data['x']
    h = (x-x[tr].mean(0))/np.maximum(x[tr].std(0),1e-12)
    if rotate:
        rotation_rng = np.random.default_rng(seed+78173)
        u,t = np.linalg.qr(rotation_rng.normal(size=(h.shape[1],h.shape[1])))
        h = h @ (u*np.where(np.diag(t)>=0,1.,-1.))
    clock=seed+113
    start = train_matched_input_sae(h[tr],clock,width=32,topk=8,steps=350)
    identity = bipolar_sae_from_basis(np.eye(h.shape[1]),32,8)
    teacher = None
    if data['labels'] is not None:
        teacher = LogisticRegression(C=1.,max_iter=600).fit(h[tr],data['labels'][tr])
    def decision_flips(model, ids):
        if teacher is None: return None
        z = matched_sae_codes(h[ids],model,8)
        rebuilt = z@model['P'].T+model['d']
        return int(np.count_nonzero(teacher.predict(rebuilt)!=teacher.predict(h[ids])))
    inputs = (h[tr],y[np.ix_(tr,a)],h[va],y[np.ix_(tr,b)],y[np.ix_(va,b)])
    guard = None if teacher is None else (lambda p: decision_flips(p,va))
    yc = y[:,c]
    scale = np.maximum(yc[tr].std(0),1e-12)
    def nrmse(pred, ids):
        return np.sqrt(np.mean((pred-yc[ids])**2,axis=0))/scale
    def score(model,encoder_bits,threshold):
        heads,fit = fit_rate_sae_readout(model,h[tr],yc[tr],h[va],yc[va],epsilon=threshold,validation_factor=.8)
        predicted = apply_rate_sae_readout(model,h[te],heads)
        errs=nrmse(predicted,te)
        rows=[]
        for j,(r,err) in enumerate(zip(fit['rows'],errs)):
            rows.append(dict(task=data['tasks'][int(c[j])], test_nrmse=float(err), passed=bool(r['passed'] and err<=threshold),
                             validation_nrmse=r['calibration_nrmse'],head_bits=r['bits'],parents=r['parents'],
                             total_bits=float(r['bits']+encoder_bits/128)))
        code = matched_sae_codes(h,model,8)
        corr, per = _cont_identification(code,data['audit'],va,te)
        rec = code[te]@model['P'].T+model['d']
        return dict(heads=rows, encoder_bits=int(encoder_bits),alignment=corr,attribute_correlations=per,
                    decision_flips=decision_flips(model,te),
                    reconstruction_nrmse=float(np.sqrt(np.mean((rec-h[te])**2)/np.var(h[tr],axis=0).mean())))
    # Ungated full raw-input linear reference, fitted on the same rows. Float32 weights and bias.
    design=np.column_stack((h,np.ones(len(h))))
    dense=np.linalg.lstsq(design[tr],yc[tr],rcond=None)[0].astype(np.float32)
    dense_va,dense_te=nrmse(design[va]@dense,va),nrmse(design[te]@dense,te)
    trial=[]
    for epsilon in tolerances:
        par,info = fit_simplicity_sae(*inputs,start=start,seed=clock,steps=steps,epsilon=epsilon,fidelity_check=guard)
        recon,_=train_rate_sae(*inputs,start=start,seed=clock,steps=steps,epsilon=epsilon,
                               mode='reconstruction',fidelity_check=guard)
        methods = dict(selected=score(par,info['selected_validation']['encoder_bits'],epsilon),
                       identity=score(identity,2,epsilon),
                       reconstruction=score(recon,info['candidates']['reconstruction']['encoder_bits'],epsilon))
        dense_rows=[dict(task=data['tasks'][int(c[j])],validation_nrmse=float(q),test_nrmse=float(t),
                         passed=bool(q<=.8*epsilon and t<=epsilon),head_bits=int(32*(h.shape[1]+1)))
                    for j,(q,t) in enumerate(zip(dense_va,dense_te))]
        trial.append(dict(dataset=dataset,seed=seed,epsilon=epsilon,selected_method=info['selected_method'],
                          methods=methods,dense_affine=dense_rows,test_rows=int(len(te)),
                          validation_guards_passed=info['selected_validation']['constraints_pass'],
                          teacher_accuracy=float(teacher.score(h[te],data['labels'][te])) if teacher is not None else None))
    return dict(dataset=dataset,seed=seed,inputs=data['inputs'],attributes=data['attributes'],
                partitions=dict(group_ids=[ids.tolist() for ids in (trg,vag,teg)],
                                row_counts=[len(ids) for ids in (tr,va,te)],
                                task_names=[[data['tasks'][int(i)] for i in cols] for cols in (a,b,c)]),
                trials=trial)


def _ext_real_aggregate(records):
    import numpy as np
    from collections import Counter
    trials = [v for rec in records for v in rec['trials']]
    summaries=[]
    for dataset,epsilon in sorted(set((r['dataset'],r['epsilon']) for r in trials)):
        group=[r for r in trials if r['dataset']==dataset and r['epsilon']==epsilon]
        all_rows=lambda key:[head for r in group for head in r['methods'][key]['heads']]
        both=[(s,i) for s,i in zip(all_rows('selected'),all_rows('identity')) if s['passed'] and i['passed']]
        n=len(all_rows('selected'))
        def mean(values):
            return float(np.mean(values)) if len(values) else None
        r=dict(dataset=dataset,epsilon=epsilon,n_seeds=len(group),n_heads=n,common=len(both),
               mean_selected_bits=mean([s['total_bits'] for s,i in both]),mean_identity_bits=mean([i['total_bits'] for s,i in both]),
               dense_affine_pass=sum(int(h['passed']) for t in group for h in t['dense_affine']),
               dense_affine_test_mean_nrmse=mean([h['test_nrmse'] for t in group for h in t['dense_affine']]),
               selected_methods=dict(Counter(t['selected_method'] for t in group)))
        for name in ('selected','identity','reconstruction'):
            r[name+'_pass']=sum(int(h['passed']) for h in all_rows(name))
            r[name+'_alignment']=mean([t['methods'][name]['alignment'] for t in group])
            flips=[t['methods'][name]['decision_flips'] for t in group]
            r[name+'_decision_flips']=sum(flips) if flips[0] is not None else None
        summaries.append(r)
    return summaries


def run_extended_real(workers=1,seeds=(21601,21611,21617,21647,21649,21661,21673,21683),
                      tolerances=(.2,.4),steps=72,rotate_inputs=False):
    """Predict disjoint real measurements and test whether reusable features reduce readout cost."""
    import multiprocessing as mp
    from threadpoolctl import threadpool_limits
    if not seeds or not tolerances or workers<1 or steps<1 or min(tolerances)<=0:
        raise ValueError('Use at least one seed, positive tolerance, worker, and training step.')
    jobs=[(dataset,seed,tolerances,steps,rotate_inputs) for dataset in ('breast_cancer','photo_china','photo_flower') for seed in seeds]
    with threadpool_limits(limits=1):
        if workers>1:
            if 'fork' not in mp.get_all_start_methods():
                raise ValueError('Use one worker on platforms without fork.')
            with mp.get_context('fork').Pool(workers) as pool:
                records=pool.map(_ext_real_trial,jobs)
        else:
            records=list(map(_ext_real_trial,jobs))
    result = dict(protocol=dict(seeds=list(seeds),thresholds=list(tolerances),steps=steps,width=32,topk=8,
                future_tasks=128,warm_steps=350,validation_factor=.8,source='scikit-learn bundled datasets load_breast_cancer and load_sample_image',
                normalization='Each input centered and scaled on training rows, common to all methods. Error measured in SDs of each fitting target.',
                Wisconsin='Eight mean measurements as inputs, 18 separate SE/worst measurements as targets. Two mean and two error measurements held out for attribute correlation only. Diagnosis trains an original logistic teacher on fit rows only; validation requires zero changes to its decisions after SAE reconstruction.',
                photography='Each bundled JPEG produces 960 nonoverlapping 16-by-16 crops grouped by 64-by-64 tiles. Eight disjoint 2-by-2 blocks observed; remaining 56 blocks predict measured intensities. Four post-hoc attributes are brightness, two signed spatial contrasts, and local RMS contrast.',
                evaluation='Use disjoint patients/spatial tiles and disjoint target columns, assigning half/quarter/remainder to fit, validation, and test. After dictionary freeze, fit heads for new tasks on training rows; calibrate compressed packets at .8 epsilon and report passes at epsilon among untouched rows. Summarize successes and paired costs together.',
                interpretation='Assignment of ordinary single SAE units to held-out observational attributes uses validation examples then reports signed correlation on test examples. These references have no claim to being uniquely correct.',
                affine='The uncompressed reference fits affine ordinary least squares directly on raw standardized inputs, then stores nine float32 weights including intercept (288 bits). Same calibration/test gates as SAE heads.',
                sampling='Repeated overlapping partitions of one patient collection and each of two fixed photos. Task occurrences and seeds are not independent samples of institutions or photographs.'),
                records=records,summary=_ext_real_aggregate(records))
    if rotate_inputs:
        result['protocol']['rotation_control'] = ('Exploratory follow-up to the measurements in native coordinates. A seed-specific random orthogonal matrix rotates the standardized inputs before all methods. All source information, tasks and example partitions are shared with the native-coordinate measurement run.')
    return result

# %% Execution of independent repeats
def _run_extended_jobs(worker, jobs, workers):
    from threadpoolctl import threadpool_limits
    if workers < 1:
        raise ValueError('workers must be at least one')
    with threadpool_limits(limits=1):
        if workers == 1:
            return list(map(worker, jobs))
        from multiprocessing import get_context, get_all_start_methods
        if 'fork' not in get_all_start_methods():
            raise ValueError('Use one worker when fork is unavailable')
        with get_context('fork').Pool(workers) as pool:
            return pool.map(worker, jobs)

# %% Controlled Boolean tests with shared clauses
def _extended_shared_case(family, seed):
    """Paired intervention on supervision in a rotated sensor model of Boolean clauses."""
    from itertools import combinations
    rng = np.random.default_rng(seed)
    _, truth, clauses = _bc_clause_inputs(family, rng)
    x = truth @ _bc_rotation(truth.shape[1], rng)
    fit, cal, test = np.split(rng.permutation(len(x)), [128, 192])
    supports = [j for k in (2, 3, 4) for j in combinations(range(truth.shape[1]), k)]
    seen = {a.tobytes() for a in np.concatenate([truth.T == 1, truth.T == 0])}
    chosen, margins = [], []
    for i in rng.permutation(len(supports)):
        support = supports[i]
        score = truth[:, support].sum(1) + (-.5 if family == 'DNF' else .5 - len(support))
        yes = score > 0
        if yes.tobytes() in seen or not all(np.any(yes[z]) and not np.all(yes[z]) for z in (fit,cal,test)):
            continue
        seen.update((yes.tobytes(), (~yes).tobytes()))
        chosen.append(list(support)); margins.append(score)
        if len(chosen)==60:
            break
    if len(chosen)<60:
        raise RuntimeError('Insufficient distinct compound functions for this draw')
    margins=np.stack(margins,axis=1)
    decisions=(margins>0).astype(float)
    tasks,valid_tasks,new_tasks=np.split(np.arange(60),[36,48])
    warm=train_matched_input_sae(x[fit],seed+17,width=32,topk=8,steps=350)
    out={}
    def score_model(model,cost):
        z=matched_sae_codes(x,model,8)
        heads,report=fit_rate_sae_readout(model,x[fit],margins[np.ix_(fit,new_tasks)],
                               x[cal],margins[np.ix_(cal,new_tasks)],validation_factor=.8)
        pred=apply_rate_sae_readout(model,x[test],heads)
        rr=[]
        for j,detail in enumerate(report['rows']):
            target=margins[test,new_tasks[j]]
            err=float(np.sqrt(np.mean((pred[:,j]-target)**2))/detail['target_scale'])
            flips=int(np.sum((pred[:,j]>0)!=(target>0)))
            rr.append(dict(bits=detail['bits'],total_bits=detail['bits']+cost/128,
                           nrmse=err,flips=flips,pass_analog=bool(detail['passed'] and err<=.20),
                           pass_strict=bool(detail['passed'] and err<=.20 and flips==0)))
        return dict(encoder_bits=cost,alignment=_cont_identification(z,truth,cal,test)[0],heads=rr)
    identity=bipolar_sae_from_basis(np.eye(8),32,8)
    out['identity']=score_model(identity,2)
    for name,y in [('margins',margins),('decisions',decisions)]:
        model,meta=fit_simplicity_sae(x[fit],y[np.ix_(fit,tasks)],x[cal],
                y[np.ix_(fit,valid_tasks)],y[np.ix_(cal,valid_tasks)],start=warm,seed=seed+947)
        picked=meta['selected_method']
        out[name]=dict(method=picked,**score_model(model,meta['candidates'][picked]['encoder_bits']))
    return dict(family=family,seed=seed,clause_literals=clauses,task_supports=chosen,methods=out)


def _extended_shared_worker(job):
    return _extended_shared_case(*job)


def run_extended_shared(workers=1,seeds=(25147,25741,26357,26861,27179,27779)):
    """Train without clause labels in two supervision regimes on identical inputs and held-out tasks."""
    jobs=[(family,s) for family in ('DNF','CNF') for s in seeds]
    return dict(protocol=dict(seeds=list(seeds),width=32,topk=8,fit_cal_test=[128,64,64],
        training_validation_test_tasks=[36,12,12],epsilon=.2,future_tasks=128,
        supervision='Rotated mixtures of true clause activations are a planted observation prior. Training and calibration receive compound margins or compound binary outcomes; same new margins test both after freezing. No individual clause or its complement is a training target.',
        evaluation='Affine packets, guard .8 epsilon. Strict test success also needs all 64 threshold decisions equal. Single-feature correlation fits a signed matching on calibration rows and evaluates on test rows.'),
        records=_run_extended_jobs(_extended_shared_worker,jobs,workers))

# %% Figures from the saved observations
def _extension_boolean_groups(logic, shared):
    """Per-teacher paired totals and clause scores for decision-faithful comparisons."""
    groups=[]
    for setting in ('Frozen network','Compound scores','Compound decisions'):
        for family in ('DNF','CNF'):
            cases=[]
            if setting=='Frozen network':
                for t in logic['cases']:
                    if t['family']!=family:continue
                    costs=[];align=[]
                    for f in t['folds']:
                        a,b=[f['methods'][q] for q in ('identity','selected')]
                        if not(a['compressed_cube_faithful'] and b['compressed_cube_faithful']):continue
                        align.append((a['alignment'],b['alignment']))
                        costs.extend((ra['total_bits'],rb['total_bits']) for ra,rb in zip(a['held_heads'],b['held_heads'])
                                     if ra['test_pass'] and rb['test_pass'])
                    if costs:
                        cases.append((len(costs),*np.sum(costs,axis=0),*np.mean(align,axis=0)))
            else:
                name='margins' if setting=='Compound scores' else 'decisions'
                for t in shared['records']:
                    if t['family']!=family:continue
                    a,b=[t['methods'][q] for q in ('identity',name)]
                    costs=[(ra['total_bits'],rb['total_bits']) for ra,rb in zip(a['heads'],b['heads'])
                           if ra['pass_strict'] and rb['pass_strict']]
                    if costs:cases.append((len(costs),*np.sum(costs,axis=0),a['alignment'],b['alignment']))
            groups.append((setting,family,np.asarray(cases)))
    return groups


def extended_sae_figures(result_zip, directory):
    """Export the three scientific figures and a multipage PDF from the saved observations."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import FuncFormatter
    with zipfile.ZipFile(result_zip) as archive:
        def read(n):return json.loads(archive.read(n+'.json'))
        logic,shared,factors,real=[read(n) for n in ('logic','shared','factors','real')]
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    navy='#193246';muted='#486272';teal='#00766D';purple='#774AA2';blue='#246884';grid='#dbe5e7'
    def page(head,sub,height=5.85):
        fig=Figure(figsize=(10,height),facecolor='white')
        FigureCanvasAgg(fig)
        fig.text(.065,.94,head,fontsize=21,color=navy,fontweight='bold',va='top')
        fig.text(.065,.855,sub,fontsize=11.2,color=muted,va='top',linespacing=1.44)
        return fig
    def style(ax,axis):
        for s in ax.spines.values():s.set_visible(False)
        ax.tick_params(labelsize=10,colors=muted,length=0,pad=5)
        ax.grid(True,axis=axis,color=grid,lw=.7)
        ax.set_axisbelow(True)
    def footer(fig,s):
        fig.text(.065,.07,s,va='center',fontsize=9.3,color=muted,linespacing=1.48)
    def cluster_stat(x):
        return np.array([100*(1-x[:,2].sum()/x[:,1].sum()), np.mean(x[:,4]-x[:,3])])
    def interval(x):
        ids=np.random.default_rng(90173).integers(len(x),size=(10000,len(x)))
        arr=x[ids]
        v=np.stack([100*(1-arr[:,:,2].sum(1)/arr[:,:,1].sum(1)),
                    (arr[:,:,4]-arr[:,:,3]).mean(1)],axis=1)
        return np.quantile(v,[.025,.975],axis=0)
    g=_extension_boolean_groups(logic,shared)
    fig=page('Does a cheaper dot product recover a clause?',
             'Change from the original feature coordinates. Right of zero means fewer bits (left panel)\nor a stronger match between an individual feature and a clause (right panel).',6.5)
    ax1,ax2=fig.subplots(1,2)
    fig.subplots_adjust(left=.26,right=.98,top=.69,bottom=.20,wspace=.24)
    yy=np.array([6.3,5.4,3.75,2.85,1.2,.3])
    for j,(ax,title) in enumerate(zip((ax1,ax2),('Amortized readout cost saved','Change in clause correlation'))):
        style(ax,'x');ax.set_title(title,fontsize=11.4,fontweight='bold',color=navy,pad=12)
        ax.axvline(0,color=navy,lw=1,alpha=.9);ax.set_ylim(-.22,6.87);ax.set_yticks(yy)
        if j==0:
            labels=[f'{setting} · {family}' for setting,family,_ in g]
            ax.set_yticks(yy,labels);ax.tick_params(axis='y',labelsize=10.5,pad=10)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}%'))
        else:ax.set_yticklabels([])
        for y,(setting,fam,rows) in zip(yy,g):
            point=cluster_stat(rows)[j];lo,hi=interval(rows)[:,j]
            color={'Frozen network':blue,'Compound scores':teal,'Compound decisions':purple}[setting]
            ax.plot([lo,hi],[y,y],color=color,lw=2.1)
            ax.scatter(point,y,s=58,color=color,edgecolor='white',linewidth=.8,zorder=3)
        for lvl in (4.6,2.03):ax.axhline(lvl,color=grid,lw=.7)
        ax.margins(x=.09)
    footer(fig,'24 independently trained networks. The planted tests use six clause mixtures per family and vary what the SAE sees\nduring fitting (the score before thresholding or just its binary decision). Cost uses jointly faithful readouts and includes\n1/128 of the encoder. Whiskers give 95% paired bootstrap intervals across whole teachers or mixtures.')
    charts=[('SAE_boolean_recovery',fig)]
    g=summarize_extended_factors(factors)
    fans=sorted({r['fan_in'] for r in g})
    fig=page('Recovery depends on how many factors a task uses',
        'Identical observations, eight hidden factors and 48 training tasks. Each point averages eight independent\nrotations. All 840 unseen readouts met the 0.20 normalized error limit with both dictionaries.',6)
    axes=fig.subplots(1,2)
    fig.subplots_adjust(left=.085,right=.975,top=.70,bottom=.23,wspace=.23)
    for j,(ax,keys,title) in enumerate(zip(axes,[('baseline_bits','fitted_bits'),('baseline_paired_r','paired_r')],
                                        ['Amortized bits per new dot product','Correlation with the planted factor'])):
        style(ax,'y');ax.set_title(title,fontsize=11.4,fontweight='bold',color=navy,pad=12)
        handles=[]
        for key,color,label,ls,mark in zip(keys,(muted,teal),('Original coordinates','Selected SAE'),('--','-'),('s','o')):
            values=np.array([[r[key] for r in g if r['fan_in']==f] for f in fans],dtype=float)
            line,=ax.plot(fans,values.mean(1),color=color,linestyle=ls,marker=mark,ms=5.7,lw=2.2,label=label)
            low,high=np.percentile(values,[0,100],axis=1)
            ax.fill_between(fans,low,high,color=color,alpha=.095,lw=0)
            handles.append(line)
        ax.set_xticks(fans);ax.set_xlabel('Factors used by each task',fontsize=10.7,color=navy,labelpad=7)
        ax.set_ylim((100,675) if j==0 else (.37,1.04))
        if j==0:ax.legend(handles=handles,loc='lower right',fontsize=9,frameon=True,facecolor='white',edgecolor='none',labelcolor=navy)
    footer(fig,'Shading spans the eight rotations. Correlation uses each declared positive/negative feature pair, matched on validation.\nCost includes the encoder spread across 128 uses. Up to six sparse readout terms or a full readout were eligible.')
    charts.append(('SAE_factor_sweep',fig))
    s=real['summary']
    fig=page('How often can the real measurements be predicted?',
        'Passing requires an independently tested readout to meet the error limit. Each mark is the fraction\nof held-out task occurrences that passed over eight repeated splits.',5.7)
    axes=fig.subplots(1,2)
    fig.subplots_adjust(left=.18,right=.976,top=.67,bottom=.26,wspace=.07)
    for j,(ax,eps) in enumerate(zip(axes,(.2,.4))):
        style(ax,'x');ax.set_title(f'Normalized RMSE ≤ {eps:.2f}',fontsize=11.4,fontweight='bold',color=navy,pad=12)
        labels=['Tumor descriptors','China photograph','Flower photograph']
        for i,ds in enumerate(['breast_cancer','photo_china','photo_flower']):
            rec=next(q for q in s if q['dataset']==ds and q['epsilon']==eps)
            for key,off,c,mark,lab in [('identity_pass',.13,muted,'s','Original coordinates'),('selected_pass',0,teal,'o','Selected SAE'),('dense_affine_pass',-.13,purple,'D','Dense affine fit')]:
                ax.scatter(100*rec[key]/rec['n_heads'],2-i+off,s=44,color=c,marker=mark,label=lab if i==0 else None,zorder=2)
        ax.set_ylim(-.48,2.52);ax.set_xlim(-5,105);ax.set_xticks([0,25,50,75,100]);ax.set_yticks([2,1,0],labels if j==0 else [])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}%'))
        if j==0:
            handles,labels_=ax.get_legend_handles_labels()
            fig.legend(handles,labels_,loc='center',bbox_to_anchor=(.54,.175),ncol=3,frameon=False,fontsize=10)
    footer(fig,'Eight observed channels predict genuinely withheld measurements. The photos have disjoint fitting and test tiles.\nRepeated splits of these two images measure performance on those images.')
    charts.append(('SAE_measured_targets',fig))
    output=directory/'SAE_extension_figures.pdf'
    with PdfPages(output) as pdf:
        for name,fig in charts:
            pdf.savefig(fig)
            fig.savefig(directory/(name+'.png'),dpi=180,facecolor='white')
    return output

# %% Run the extension
def run_extended_sae_study(output='SAE_extension_results.zip',workers=1):
    """Fit all new dictionaries and write the experiments on synthetic and measured data."""
    from importlib.metadata import version
    import platform, tempfile
    output=Path(output)
    if workers<1:
        raise ValueError('Set workers to a positive integer.')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent,delete=False) as handle:
        temp=Path(handle.name)
    try:
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as archive:
            def save(name,obj):
                archive.writestr(name+'.json',json.dumps(obj,default=serial,allow_nan=False))
            save('protocol',dict(python=platform.python_version(),packages={name:version(name) for name in
                ('numpy','scipy','scikit-learn','matplotlib','threadpoolctl')},width=32,topk=8,
                future_tasks=128,fit_steps=72,warm_steps=350,primary_tolerance=.20,
                main=['logic','shared','factors','real'],sensitivities=['factors_rich','real_rotated']))
            archive.writestr('README.txt',
                'All primary comparisons use the same Top-8 architecture, 32 available nonnegative features, and a signed-identity control. '
                'Cost combines a decodable finite affine message with the encoder cost amortized over 128 uses. All tolerances are normalized RMSE in units of training target SD. '
                'The SAE never trains directly on the evaluated clause or latent-attribute labels.\n\n'
                'logic.json contains 12 new DNF and 12 new CNF teachers, independent signed formulas, exact network weights, four rotations of the eight native neuron tasks, splits, rates and matched semantic scores. '
                'In the Boolean figure a trained network must preserve all 256 decisions as well as each preactivation row. '
                'shared.json is a separate planted sensor model. Inputs are linear mixtures of eight known clauses. Reused clause structure is supplied by the generator. For each mixture, only the training and model-selection supervision changes across arms. Final test tasks require the same unseen compound margins and exact test decisions.\n\n'
                'factors.json varies task density with the same observed inputs and seeds, with support and task IDs held out as described in its protocol. '
                'factors_rich.json increases the number of training tasks on the same training supports, leaving the evaluation bank fixed. '
                'real.json predicts held-out image or cell measurements from other measurements. Patient groups and spatial tiles stay disjoint. '
                'real_rotated.json repeats the real experiment after orthogonal mixing of the eight observed channels. This diagnostic was motivated by the unrotated result. '
                'Entries with no joint passes have no paired cost estimate.\n\n'
                'Reproduce the study with the project script flag --extend-rate-sae. Regenerate plots from this archive alone with --plot-rate-sae.\n')
            save('logic',run_extended_logic(workers=workers))
            save('shared',run_extended_shared(workers=workers))
            save('factors',run_extended_factors(workers=workers))
            save('factors_rich',run_extended_factors(fan_ins=(6,8),donor_draws=12,workers=workers))
            save('real',run_extended_real(workers=workers))
            save('real_rotated',run_extended_real(workers=workers,rotate_inputs=True))
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return output

# %% Single-network teachers and partitions
def _restore_single_sae_cache(function,settings):
    from functools import lru_cache
    return lru_cache(**settings)(function)


def _serialize_single_sae_cache(cached):
    return _restore_single_sae_cache,(cached.__wrapped__,cached.cache_parameters())


def _single_sae_jobs(worker,jobs,workers):
    """Use fresh workers so repeated studies never fork an initialized native LP solver."""
    from threadpoolctl import threadpool_limits
    if workers<1:
        raise ValueError('workers must be positive')
    if workers==1:
        with threadpool_limits(1):
            return list(map(worker,jobs))
    from joblib import Parallel,delayed,parallel_config
    # Notebook definitions have no importable module. Serialize cached functions by value.
    reducers={type(_witness_catalogue):_serialize_single_sae_cache} if worker.__module__=='__main__' else {}
    with parallel_config(backend='loky',inner_max_num_threads=1,forward_reducers=reducers):
        return Parallel(n_jobs=workers)(delayed(worker)(job) for job in jobs)


def make_single_sae_case(phase, family, case):
    """A single frozen teacher. Only the evaluator receives its symbolic annotations."""
    offsets={'development':48017,'confirmation':880301,'replication':1480277}
    if phase not in offsets or family not in ('DNF','CNF') or case<0:
        raise ValueError('Invalid single-teacher case')
    seed=offsets[phase]+131*case+(4801 if family=='CNF' else 0)
    bits,formula,truth,label=_ext_logic_formula(family,case,seed)
    w,ex,net_seed,_=_tc_fit_network(1.5*bits,label,seed+152001)
    decision=ex['logits'].argmax(1)
    if not np.array_equal(label,decision):
        raise ValueError('Original teacher does not represent its Boolean function')
    fit,val,test=np.split(np.random.default_rng(seed+41511).permutation(len(bits)),[128,192])
    return dict(phase=phase,family=family,case=int(case),seed=int(seed),teacher_seed=int(net_seed),
        bits=bits,h=ex['h1'],w=w,out=decision,truth=truth,formula=formula,fit=fit,val=val,test=test)


def single_sae_archived_cases(blind_pack,private_pack,replica_pack,prior_results):
    """Reopen the original seven frozen teachers in their own truth-table ordering."""
    bits,clauses,ex,maps,_=load_saved_dnf_state(blind_pack,private_pack,8)
    data=[('original','DNF',bits,clauses,ex['h1'],maps['w'],
          np.column_stack([dnf_y(bits,[t]) for t in clauses]))]
    for name,bb,terms,h,_,mapping in matched_replica_teachers(replica_pack):
        data.append((name,'DNF',bb,terms,h,mapping['w'],np.column_stack([dnf_y(bb,[t]) for t in terms])))
    with zipfile.ZipFile(prior_results) as z: cnfs=json.loads(z.read('trained_cnf.json'))['cases']
    for rec in cnfs:
        w={k:np.asarray(x) for k,x in rec['weights'].items()}
        bb,atoms,_=_tc_inputs(rec['clauses'])
        h=np.maximum(1.5*bb.astype(float)@w['W1'].T+w['b1'],0)
        data.append((rec['name'],'CNF',bb,rec['clauses'],h,w,atoms))
    cases=[]
    for i,(name,family,bb,terms,h,w,atoms) in enumerate(data):
        seed=983221+131*i
        fit,val,test=np.split(np.random.default_rng(seed+41511).permutation(len(h)),[128,192])
        label=_single_decision(w)(h@w['W2'].T+w['b2'])
        if not np.array_equal(label,atoms.any(1) if family=='DNF' else atoms.all(1)):
            raise ValueError('Original frozen teacher contradicts its supplied answer key.')
        cases.append(dict(phase='archived',family=family,case=name,seed=seed,bits=bb,h=h,w=w,
                          out=label,truth=atoms,formula=terms,fit=fit,val=val,test=test))
    return cases


def _single_archived_job(case):
    return _single_experiment_case(case,True)

# %% Local certificates and minimum-cost covers
from functools import lru_cache

@lru_cache(maxsize=4)
def _witness_catalogue(dim):
    """Every nonempty signed subcube of up to ten named binary coordinates."""
    from itertools import combinations, product
    import numpy as np
    if not 1<=dim<=10:
        raise ValueError('Exact subcube enumeration supports one to ten raw binary coordinates.')
    cube=((np.arange(2**dim)[:,None]>>np.arange(dim)) & 1).astype(bool)
    terms=[]; evaluations=[]; parents=[]
    index={}
    for size in range(1,dim+1):
        for support in combinations(range(dim),size):
            sub=cube[:,support]
            for signs in product((False,True),repeat=size):
                term=tuple(int(j+1 if v else -j-1) for j,v in zip(support,signs))
                parents.append([index[term[:i]+term[i+1:]] for i in range(size)] if size>1 else [])
                index[term]=len(terms)
                terms.append(term)
                evaluations.append(np.all(sub==signs,axis=1))
    padded=np.full((len(terms),dim),-1,int)
    for i,ancestors in enumerate(parents): padded[i,:len(ancestors)]=ancestors
    return tuple(terms),np.asarray(evaluations,dtype=bool).T,padded


def _witness_ids(bits):
    import numpy as np
    b=np.asarray(bits)
    if b.ndim!=2 or not np.all((b==0)|(b==1)):
        raise ValueError('Subcube certificates require a binary example-by-input matrix.')
    return b.astype(int)@(1<<np.arange(b.shape[1]))


def _witness_side(table,parents,ids,labels,orientation,terms,dim):
    import numpy as np
    on=table[ids[labels==orientation]]
    off=table[ids[labels!=orientation]]
    pure=~off.any(axis=0)
    relevant=on.any(axis=0)
    nonprime=np.any(pure[np.maximum(parents,0)] & (parents>=0),axis=1)
    use=np.flatnonzero(pure & relevant & ~nonprime)
    # Each signed literal costs a continuation bit, a variable name and its sign.
    # Each term also has a list continuation bit and a literal-list terminator.
    weights=np.array([2+(2+(dim-1).bit_length())*len(terms[i]) for i in use],int)
    return use,on[:,use],weights


def _witness_cover(indices, cover, costs, limit):
    """Enumerate minimum-code covers; a no-good row excludes each complete previous solution."""
    import numpy as np
    from scipy.optimize import milp, Bounds, LinearConstraint
    from scipy.sparse import csr_matrix, vstack
    if not len(cover):return [tuple()],True
    if not len(indices) or not np.all(cover.any(axis=1)):
        return [], True
    mat=csr_matrix(cover,dtype=float);lb=np.ones(len(cover));ub=np.full(len(cover),np.inf)
    answers=[];optimum=None
    for _ in range(limit+1):
        result=milp(costs,integrality=np.ones(len(indices)),bounds=Bounds(0,1),
                    constraints=LinearConstraint(mat,lb,ub),options={'mip_rel_gap':0.0})
        if result.status==2:return answers,True
        if not result.success:raise RuntimeError('Exact subcube cover failed: '+str(result.message))
        sol=np.flatnonzero(result.x>.5)
        value=int(costs[sol].sum())
        if optimum is not None and value>optimum:return answers,True
        if len(answers)==limit:return answers,False
        if optimum is None:optimum=value
        answers.append(tuple(int(i) for i in indices[sol]))
        # No optimal solution can contain the entire current solution plus costly extra terms.
        mat=vstack([mat,csr_matrix((np.ones(len(sol)),(np.zeros(len(sol),int),sol)),shape=(1,len(indices)))],format='csr')
        lb=np.r_[lb,-np.inf];ub=np.r_[ub,len(sol)-1]
    raise RuntimeError('Unreachable subcube enumeration state')


def _witness_greedy(indices,cover,costs):
    import numpy as np
    remaining=np.ones(len(cover),bool)
    picked=[]
    while remaining.any():
        gain=cover[remaining].sum(0)
        j=int(np.argmax(gain/costs))
        if not gain[j]:raise RuntimeError('No cover for a training witness')
        picked.append(j)
        remaining &= ~cover[:,j]
    for j in reversed(picked.copy()):
        alternative=[k for k in picked if k!=j]
        if cover[:,alternative].any(axis=1).all():picked.remove(j)
    return tuple(int(i) for i in indices[picked])


def _witness_dicts(bits_fit,decision_fit,bits_val,decision_val,bits_all,*,max_optima=12):
    import numpy as np
    bf,bv,ba=(np.asarray(q) for q in (bits_fit,bits_val,bits_all))
    if bf.ndim!=2 or bv.ndim!=2 or ba.ndim!=2 or bv.shape[1]!=bf.shape[1] or ba.shape[1]!=bf.shape[1]:
        raise ValueError('The raw input matrices must use the same named Boolean coordinates.')
    it,iv,ia=map(_witness_ids,(bf,bv,ba))
    dim=bf.shape[1];terms,table,parents=_witness_catalogue(dim)
    yt,yv=np.asarray(decision_fit),np.asarray(decision_val)
    if yt.shape!=(len(bf),) or yv.shape!=(len(bv),) or not np.all(np.isin(np.r_[yt,yv],[0,1])) or not len(yt):
        raise ValueError('Provide a binary teacher decision for each labeled row.')
    union=np.r_[it,iv]; y=np.r_[yt,yv]
    if any(len(set(y[union==j]))>1 for j in np.unique(union)):
        raise ValueError('Inconsistent teacher decisions on identical raw assignments')
    if len(np.unique(y))<2:
        raise ValueError('The witness method requires both binary decisions among its labeled rows.')
    support_cost=lambda t:2+(2+(dim-1).bit_length())*len(t)
    def build(ids,orientation):
        ix=np.asarray(sorted(ids),int)
        sub=table[ia][:,ix]
        footprint=2+sum(support_cost(terms[i]) for i in ix)
        features=[list(terms[i]) for i in ix]
        signal=sub.any(axis=1)
        return dict(orientation=int(orientation),terms=features,activations=sub.astype(float),
                    prediction=np.where(signal,orientation,1-orientation).astype(int),clause_bits=footprint)
    def fit(observed,truth,check,actual):
        solutions=[]; side_data={}
        for orientation in (0,1):
            use,cov,cost=_witness_side(table,parents,observed,truth,orientation,terms,dim)
            covers,exhausted=_witness_cover(use,cov,cost,max_optima)
            side_data[orientation]=(use,cov,cost,exhausted)
            for ids in covers:
                width=2+sum(support_cost(terms[i]) for i in ids)
                signal=table[check][:,ids].any(axis=1)
                error=int(np.sum(np.where(signal,orientation,1-orientation)!=actual))
                solutions.append((error,width,orientation,tuple(sorted(ids))))
        if not solutions:raise RuntimeError('Both binary decision covers are infeasible')
        solutions.sort()
        err,width,side,ids=solutions[0]
        equal=[q for q in solutions if q[:2]==(err,width)]
        return side,ids,side_data,equal
    side,ids,info,opts=fit(union,y,np.asarray([],int),np.asarray([],int))
    use,cov,cost,exhausted=info[side]
    md=build(ids,side)
    winning_sides=set(q[2] for q in opts)
    complete=all(info[o][3] for o in winning_sides)
    md.update(optimal_covers_listed=len(opts),all_optima_enumerated=bool(complete),
            alternatives=[dict(orientation=q[2],terms=[list(terms[i]) for i in q[3]]) for q in opts],
            prime_count=int(len(use)))
    alternatives=[set(q[3]) if q[2]==side else set() for q in opts]
    forced=set.intersection(*alternatives)
    # An intersection over a truncated list is only an upper bound on essential terms.
    md['common_terms_among_listed']=[list(terms[i]) for i in sorted(forced)]
    hside,hids,_,_=fit(it,yt,iv,yv)
    return dict(mdl=md,fit_only=build(hids,hside),
                greedy=build(_witness_greedy(use,cov,cost),side),all_prime=build(use,side),
                stable=build(forced,side))


def witness_proposals(bits_fit,decision_fit,bits_val,decision_val,bits_all,seed=0):
    """Infer local sufficient events from one frozen teacher's raw input/decision pairs.

    mdl uses 128 fitting plus 64 calibration labels in the standard split. fit_only
    builds both minimum-cost orientation-specific covers on the fitting labels and
    chooses among ties/orientations on calibration. The final test decisions and
    all private clause annotations stay outside this interface. When orientation
    is zero an event represents the violation of an inferred CNF clause.
    """
    return _witness_dicts(bits_fit,decision_fit,bits_val,decision_val,bits_all)

# %% Boolean identifiability controls
def witness_known_orientation(bits_fit,decision_fit,bits_val,decision_val,bits_all,orientation):
    """Control supplied the outer logical gate, with no supplied constituent/count."""
    import numpy as np
    if orientation not in (0,1):
        raise ValueError('Specify zero for violations of CNF or one for terms of DNF.')
    x=np.asarray(bits_all); dim=x.shape[1]
    ids=np.r_[_witness_ids(bits_fit),_witness_ids(bits_val)]
    y=np.r_[decision_fit,decision_val]
    terms,table,parents=_witness_catalogue(dim)
    use,cov,cost=_witness_side(table,parents,ids,y,orientation,terms,dim)
    opts,done=_witness_cover(use,cov,cost,12)
    if not opts:raise RuntimeError('No consistent known-orientation cover')
    chosen=min(tuple(sorted(q)) for q in opts)
    activations=table[_witness_ids(x)][:,chosen]
    return dict(terms=[list(terms[j]) for j in chosen],orientation=int(orientation),
        activations=activations.astype(float),prediction=np.where(activations.any(1),orientation,1-orientation),
        clause_bits=2+sum(2+(2+(dim-1).bit_length())*len(terms[j]) for j in chosen),
        optimal_covers_listed=len(opts),all_optima_enumerated=bool(done))


def _witness_private_score(options,truth,labels,test):
    import numpy as np
    def values(acts):
        return {min(x.astype('uint8').tobytes(),(~x).astype('uint8').tobytes())
                for x in np.asarray(acts,bool).T}
    planted=values(truth)
    out={}
    for name,m in options.items():
        learned=values(m['activations'])
        hits=len(planted & learned)
        out[name]=dict(clause_bits=m['clause_bits'],orientation=m['orientation'],terms=m['terms'],
                  matched=hits,planted=len(planted),emitted=len(learned),
                  f1=float(2*hits/(len(planted)+len(learned))),all_clauses_exact=learned==planted,
                  unseen_errors=int(np.sum(m['prediction'][test]!=labels[test])),
                  cube_errors=int(np.sum(m['prediction']!=labels)))
    return out


def _witness_audit_case(job):
    import numpy as np
    phase,family,case=job
    s=make_single_sae_case(phase,family,case)
    tr,va,te=s['fit'],s['val'],s['test'];x,y=s['bits'],s['out']
    result=witness_proposals(x[tr],y[tr],x[va],y[va],x)
    result['known_orientation']=witness_known_orientation(x[tr],y[tr],x[va],y[va],x,int(family=='DNF'))
    summary=_witness_private_score(result,s['truth'],y,te)
    md=result['mdl']
    fit_opt={k:md[k] for k in ('all_optima_enumerated','alternatives','common_terms_among_listed')}
    if not summary['mdl']['cube_errors']:
        # Missing constraints can only improve the training optimum. If every cheapest
        # training cover was enumerated, retaining those valid on the full cube
        # characterizes ALL full-cube optimal explanations at the same price.
        alternatives=[]
        for alt in md['alternatives']:
            hits=np.column_stack([np.all(x[:,np.abs(t)-1]==(np.asarray(t)>0),axis=1) for t in alt['terms']])
            oracle=np.where(hits.any(1),alt['orientation'],1-alt['orientation'])
            if np.array_equal(oracle,y):alternatives.append(alt)
        if md['all_optima_enumerated']:
            full=dict(alternatives=alternatives,all_optima_enumerated=True,minimum_bits=md['clause_bits'])
        else:full=None
    else:full=None
    if full is None:
        full_md=_witness_dicts(x,y,x[:0],y[:0],x)['mdl']
        full=dict(alternatives=full_md['alternatives'],all_optima_enumerated=full_md['all_optima_enumerated'],
                  minimum_bits=full_md['clause_bits'])
    hitcounts=[]
    for alt in full['alternatives']:
        hits=np.column_stack([np.all(x[:,np.abs(t)-1]==(np.asarray(t)>0),axis=1) for t in alt['terms']])
        trues=np.asarray(s['truth'],bool)
        paired=(hits[:,:,None]==trues[:,None,:]).all(0) | (hits[:,:,None]!=trues[:,None,:]).all(0)
        hitcounts.append(int(np.sum(paired.any(axis=0))))
    exact=[n==s['truth'].shape[1] and len(alt['terms'])==n for alt,n in zip(full['alternatives'],hitcounts)]
    full.update(n_fit_optima=len(md['alternatives']),planted_among_cheapest=any(exact),all_cheapest_planted=all(exact),
                intersection_min_hits=min(hitcounts),max_hits=max(hitcounts))
    return dict(phase=phase,family=family,case=case,methods=summary,fit_optima=fit_opt,full_audit=full)


def witness_counterexamples():
    """Exhaustive, decision-only diagnostics on parity and equivalent irredundant covers."""
    import numpy as np
    x=((np.arange(256)[:,None]>>np.arange(8)) & 1)
    events={}
    for name,y in [('parity8',x.sum(1)%2),
                   ('cyclic_ambiguity',((x[:,3]==1) | ((x[:,:3].sum(1)>0)&(x[:,:3].sum(1)<3))).astype(int))]:
        options=_witness_dicts(x,y,x[:0],y[:0],x,max_optima=8)
        md=options['mdl']
        rec=dict(bits=md['clause_bits'],number_of_terms=len(md['terms']),optima=md['optimal_covers_listed'],
                 exhaustive=md['all_optima_enumerated'],truth_table_errors=int(np.sum(md['prediction']!=y)))
        if name=='cyclic_ambiguity':rec['alternative_presentations']=md['alternatives']
        events[name]=rec
    return events


def run_witness_diagnostics(workers=1,development=12,confirmation=16):
    jobs=[(phase,fam,i) for phase,k in [('development',development),('confirmation',confirmation)] for fam in ('DNF','CNF') for i in range(k)]
    results=_single_sae_jobs(_witness_audit_case,jobs,workers)
    return dict(records=results,controls=witness_counterexamples())

# %% Decoder-active single-unit detectors
def _certificate_threshold(values, labels):
    """Training threshold maximizing held-in balanced accuracy, treating equality as false."""
    values=np.asarray(values,float)
    positive=np.asarray(labels,bool)
    if not positive.any() or positive.all():
        return (float(values.min()-1.) if positive.all() else float(values.max())), .5
    order=np.argsort(values,kind='stable')
    v,yp=values[order],positive[order]
    ends=np.r_[np.where(np.diff(v)!=0)[0]+1,len(v)]
    pos=np.r_[0,np.cumsum(yp)]
    ix=np.r_[0,ends]
    acc=.5*(1-pos[ix]/pos[-1]+(ix-pos[ix])/(len(v)-pos[-1]))
    best=ix[int(np.flatnonzero(acc==acc.max())[len(np.flatnonzero(acc==acc.max()))//2])]
    cut=(v[0]-max(1.,abs(v[0]))*1e-8 if best==0 else v[-1] if best==len(v)
         else .5*(v[best-1]+v[best]))
    return float(cut),float(acc.max())


def _certificate_quality(z,y,threshold):
    y=np.asarray(y,float)
    p=y>.5
    if np.all(p) or not np.any(p):
        return 0.,.5
    pred=z>threshold
    ba=.5*(pred[p].mean()+(~pred[~p]).mean())
    den=np.linalg.norm(z-z.mean())*np.linalg.norm(y-y.mean())
    r=np.dot(z-z.mean(),y-y.mean())/den if den>1e-11 else 0.
    return float(r),float(ba)


def _certificate_directions(x,y,variants):
    """Learn linear and rectified discriminants using only inferred predicate responses."""
    from scipy.optimize import minimize
    from scipy.special import expit
    n,d=x.shape
    yy=np.asarray(y,float)
    prior=yy.mean()
    if not 0<prior<1:
        return []
    X=np.column_stack((x,np.ones(n)))
    A=X.T@X/n+np.diag([.008]*d+[0.])
    beta=np.linalg.solve(A,X.T@yy/n)
    out=[('linear',beta)]
    if 'logistic' in variants:
        weights=np.where(yy>.5,.5/prior,.5/(1-prior))
        def logloss(b):
            s=X@b
            loss=np.mean(weights*(np.logaddexp(0.,s)-yy*s))+.001*np.sum(b[:-1]**2)
            g=X.T@(weights*(expit(s)-yy))/n;g[:-1]+=.002*b[:-1]
            return loss,g
        logb=minimize(logloss,beta,method='L-BFGS-B',jac=True,options={'maxiter':70,'gtol':3e-6}).x
        out.append(('logistic',logb))
    if 'hinge' in variants:
        starts=[beta.copy()]
        if 'logistic' in variants:
            a=logb.copy();a/=max(np.std(X@a),1e-6);a[-1]+=.35
            starts.append(a)
        # A ReLU detector should suppress false firings while its positive responses
        # approximate the same predicate value. Squared-hinge classification alone
        # would permit very different amplitudes at the positive examples.
        weights=np.where(yy>.5,.5/prior,.5/(1-prior))
        def reloss(b):
            s=X@b;pred=np.maximum(s,0.);err=pred-yy
            # Small leaky penalty on cold positives makes all-negative regions escapable.
            cold=np.minimum(s,0.)*yy
            loss=np.mean(weights*(err*err+.03*(cold*cold-2*cold)))+.0008*np.sum(b[:-1]**2)
            g=X.T@(2*weights*(err*(s>0)+.03*(cold-1.)*(s<=0)*yy))/n
            g[:-1]+=.0016*b[:-1]
            return loss,g
        for v in starts:
            b=minimize(reloss,v,method='L-BFGS-B',jac=True,options={'maxiter':85,'gtol':1e-5}).x
            out.append(('hinge',b))
    return out


def fit_certificate_sae(h_fit, targets_fit, h_val, targets_val, *, seed=0, width=32, topk=8,
                        variant='hinge'):
    """Compile teacher-inferred predicates into named, decoder-active single ReLU units.

    Each requested detector is one affine row of an invertible d-dimensional
    coordinate change followed by its positive/negative ReLU pair. At most d
    entries are active, so Top-K preserves exact reconstruction when K >= d.
    The positive half-unit, with its fitted scalar threshold, has to express the
    predicate individually. Reconstruction does not rely on a bypass or raw inputs.
    The result contains only standard D/e/P/d parameters and portable diagnostics.
    """
    from scipy.linalg import null_space
    x,v=np.asarray(h_fit,float),np.asarray(h_val,float)
    y,vy=np.asarray(targets_fit,float),np.asarray(targets_val,float)
    if variant not in ('linear','logistic','hinge'):
        raise ValueError('Choose linear, logistic, or hinge.')
    if x.ndim!=2 or v.ndim!=2 or not len(x) or not len(v) or x.shape[1]!=v.shape[1] or x.shape[1]==0:
        raise ValueError('The two splits need nonempty aligned hidden-state matrices.')
    d=x.shape[1]
    if width<2*d or not d<=topk<=width:
        raise ValueError('Signed pairs require at least 2d slots and K at least d.')
    if y.ndim!=2 or vy.ndim!=2 or y.shape!=(len(x),vy.shape[1]) or len(vy)!=len(v):
        raise ValueError('Targets must identify aligned predicate columns on the two splits.')
    if not all(np.isfinite(a).all() for a in (x,v,y,vy)) or not np.isin(y,[0.,1.]).all() or not np.isin(vy,[0.,1.]).all():
        raise ValueError('Finite hidden states and binary predicate targets are required.')
    center=x.mean(0); xc=x-center
    val,u=np.linalg.eigh(xc.T@xc/len(xc))
    white=(u*(1./np.sqrt(np.maximum(val,np.maximum(np.max(val)*1e-5,1e-9)))))@u.T
    xx=xc@white
    fitdirs=('linear',) if variant=='linear' else ('linear','logistic') if variant=='logistic' else ('linear','logistic','hinge')
    direction=[];bias=[];details=[];indices=[]
    for j in range(y.shape[1]):
        if len(direction)>=d:break
        opts=_certificate_directions(xx,y[:,j],fitdirs)
        if not opts:continue
        # Enforce a small noncollinear component, permitting an actual inverse decoder.
        span=np.linalg.qr(np.stack(direction).T,mode='reduced')[0] if direction else np.empty((d,0))
        choices=[]
        for kind,beta in opts:
            a=white@beta[:-1];norm=np.linalg.norm(a)
            if norm<1e-9:continue
            b=(beta[-1]-np.dot(center,a))/norm;a=a/norm
            remainder=a-span@(span.T@a)
            frac=float(np.linalg.norm(remainder))
            if frac<.11:
                if frac<1e-9:
                    remainder=null_space(span.T)[:,0]
                else:
                    remainder/=frac
                a=a+(.11-frac)*remainder
                a/=np.linalg.norm(a)
                b=(beta[-1]/norm)-np.dot(center,a)
            q=x@a; qv=v@a
            # A moderate family of thresholds controls false versus graded firings;
            # all intercept proposals and scalar decision thresholds use fitting rows.
            offsets=[float(b),float(-q.min()+.05*np.std(q))]
            if variant!='linear':
                offsets+=(-np.quantile(q,[.2,.4,.6,.75,.88])).tolist()
                cut,_=_certificate_threshold(q,y[:,j]);offsets.extend([-cut,-cut+.25*np.std(q)])
            for offset in offsets:
                z=np.maximum(q+offset,0.); zv=np.maximum(qv+offset,0.)
                t,ba=_certificate_threshold(z,y[:,j])
                tr,_=_certificate_quality(z,y[:,j],t)
                vr,va=_certificate_quality(zv,vy[:,j],t)
                # All fitting and calibration choices are independent of the original clauses.
                score=.66*vr+.34*(2*va-1.)
                score=.66*score+.34*(.66*tr+.34*(2*ba-1.))
                choices.append((score,vr,va,kind,a,offset))
        if not choices:continue
        _,vr,va,kind,a,offset=max(choices,key=lambda x:x[0])
        direction.append(a);bias.append(offset);indices.append(j)
        details.append(dict(proposal=kind,validation_r=vr,validation_balanced_accuracy=va))
    m=len(direction)
    if m:
        rows=np.stack(direction)
        fill=null_space(rows).T
        rows=np.vstack([rows,fill])
    else:rows=np.eye(d)
    if rows.shape!=(d,d):raise ArithmeticError('Independent affine coordinate completion failed.')
    # Numerical safeguard affects all named rows only in ill-conditioned cases.
    uu,ss,vv=np.linalg.svd(rows,full_matrices=False)
    clipped=bool(ss.min()<ss.max()/300.)
    if clipped:rows=(uu*np.maximum(ss,ss.max()/300.))@vv
    basis=rows.astype(np.float32)
    bias=np.asarray(bias+[0.]*(d-m),dtype=np.float32)
    inverse=np.linalg.inv(basis.astype(float))
    D=np.zeros((width,d),np.float32);D[:d]=basis;D[d:2*d]=-basis
    e=np.zeros(width,np.float32);e[:d]=bias;e[d:2*d]=-bias
    P=np.zeros((d,width),np.float32);P[:,:d]=inverse;P[:,d:2*d]=-inverse
    params=dict(D=D,e=e,P=P,d=(-inverse@bias).astype(np.float32))
    z=matched_sae_codes(x,params,topk)
    thresholds=[_certificate_threshold(z[:,i],y[:,j])[0] for i,j in enumerate(indices)]
    return params,dict(variant=variant,concept_ids=list(range(m)),target_indices=indices,thresholds=thresholds,
                       n_predicates=y.shape[1],orthogonal_residual_count=d-m,condition=float(np.linalg.cond(basis)),
                       clipped_singular_values=clipped,details=details,
                       encoder_bits=int(2+32*(d*d+d)))


def certificate_sae_predictions(hidden, params, meta, *, topk=8):
    """Binary outputs of the declared single units, in meta['target_indices'] order."""
    z=matched_sae_codes(np.asarray(hidden,float),params,topk)
    return z[:,meta['concept_ids']]>np.asarray(meta['thresholds'])


def certificate_sae_diagnostics(hidden,params,meta,weights,orientation=1,*,topk=8):
    """Separate original W reconstruction, named-feature-only decisions and a representation ablation."""
    h=np.asarray(hidden,float);z=matched_sae_codes(h,params,topk)
    w=weights
    def decide(q):
        return (np.maximum(q,0.)@w['W3'].T+w['b3']).argmax(1)
    source=h@w['W2'].T+w['b2'];labels=decide(source)
    rec=z@params['P'].T+params['d'];estimate=rec@w['W2'].T+w['b2']
    pos=meta['concept_ids']; c=w['W2']@params['P'][:,pos]
    # This is a change in representation coordinates; it need not correspond
    # to a realizable intervention on raw Boolean inputs.
    muted=estimate-z[:,pos]@c.T
    flags=certificate_sae_predictions(h,params,meta,topk=topk)
    formula=np.where(flags.any(1),orientation,1-orientation)
    return dict(W_decision_flips=int(np.sum(decide(estimate)!=labels)),rows=len(h),
                max_abs_native_error=float(np.abs(estimate-source).max()),
                max_abs_reconstruction_error=float(np.abs(rec-h).max()),
                concept_decision_accuracy=float(np.mean(formula==labels)),
                concept_decision_balanced_accuracy=float(np.mean([np.mean(formula[labels==j]==j) for j in np.unique(labels)])),
                muted_named_unit_decision_flips=int(np.sum(decide(muted)!=decide(estimate))),
                C_named_col_norms=np.linalg.norm(c,axis=0).tolist(),
                decoder_named_col_norms=np.linalg.norm(params['P'][:,pos],axis=0).tolist())

# %% Numerical tests of single-unit representability
def certificate_probe_bounds(hidden, truth):
    """Whole-cube, truth-supervised diagnostics for individual affine directions.

    A thresholded affine detector is exact iff a strict separating hyperplane exists.
    A ReLU is a perfect two-level indicator up to sign/scale iff it can equal one
    on either class and zero on the other. These facts apply to individual hinges
    in a signed-pair code; competition in a general Top-K is a richer class.
    """
    from scipy.optimize import linprog
    h=np.asarray(hidden,float);ts=np.asarray(truth,bool)
    if h.ndim!=2 or ts.ndim!=2 or h.shape[0]!=len(ts):
        raise ValueError('Supply aligned hidden states and Boolean attributes.')
    sd=h.std(0);x=np.column_stack(((h-h.mean(0))/np.where(sd>1e-8,sd,1.),np.ones(len(h))))
    bounds=[(None,None)]*x.shape[1]
    # Remove exact observed state duplicates solely to establish an information limit.
    _,group=np.unique(h,axis=0,return_inverse=True)
    rows=[]
    for y in ts.T:
        lines=np.zeros((int(group.max())+1,2),int);np.add.at(lines,(group,y.astype(int)),1)
        balanced_oracle=.5*np.max(lines/np.maximum(lines.sum(0),1),axis=1).sum()
        collision=int(np.min(lines,axis=1).sum())
        sep=False;ones=False;zeros=False
        if not collision:
            sign=np.where(y,1.,-1.)
            lp=linprog(np.zeros(x.shape[1]),A_ub=-sign[:,None]*x,b_ub=-np.ones(len(h)),bounds=bounds,method='highs')
            sep=bool(lp.success and np.min(sign*(x@lp.x))>.999)
            if sep:
                for inverse in (False,True):
                    pos=(~y if inverse else y)
                    if not pos.any() or pos.all():
                        ok=True
                    else:
                        lp=linprog(np.zeros(x.shape[1]),A_ub=x[~pos],b_ub=np.zeros((~pos).sum()),
                               A_eq=x[pos],b_eq=np.ones(pos.sum()),bounds=bounds,method='highs')
                        ok=bool(lp.success and np.max(np.abs(x[pos]@lp.x-1.))<1e-5 and np.max(x[~pos]@lp.x)<1e-5)
                    if inverse:zeros=ok
                    else:ones=ok
        rows.append(dict(collision_min_errors=collision,collision_best_balanced_accuracy=float(balanced_oracle),
                         affine_separable=sep,positive_relu_indicator=ones,negative_relu_indicator=zeros,
                         either_exact_relu_indicator=ones or zeros))
    return dict(clauses=rows,distinct_hidden_states=int(group.max()+1),cube_size=len(h))


def _certificate_probe_bound_job(job):
    phase,family,i=job
    r=make_single_sae_case(phase,family,i)
    return dict(phase=phase,family=family,case=i,**certificate_probe_bounds(r['h'],r['truth']))


def run_certificate_probe_bounds(workers=1,development=12,confirmation=16):
    """Independent truth-supervised representability audit performed after all method fitting."""
    jobs=[(phase,fam,i) for phase,n in [('development',development),('confirmation',confirmation)]
          for fam in ('DNF','CNF') for i in range(n)]
    records=_single_sae_jobs(_certificate_probe_bound_job,jobs,workers)
    return dict(evaluation='Full-cube, truth-supervised linear programming. Uses held-out labels solely to audit existence of an exact threshold probe or two-level ReLU realization. A general Top-K gate can implement additional functions.',records=records)


def certificate_correlation_control():
    """A fixed-width Top-2 SAE can raise correlation without changing its binary feature or output."""
    # For s>0 Top-2 keeps (B+s, B+2s), whose difference is s.
    # For s<0 it keeps (B-s, B-2s), whose difference in the other order is s.
    # The positive named unit is identically zero on negative inputs and nearly
    # constant on positive inputs for large B, regardless of its decision accuracy.
    h=np.linspace(-1,1,256).reshape(-1,1);y=h[:,0]>0
    rows=[]
    for b in (0.,1.,10.,100.):
        p=dict(D=np.array([[1.],[2.],[-1.],[-2.]],np.float32),e=np.full(4,b,np.float32),
               P=np.array([[-1.,1.,1.,-1.]],np.float32),d=np.zeros(1,np.float32))
        z=matched_sae_codes(h,p,2)
        pred=z@p['P'].T+p['d']
        r=float(np.corrcoef(y,z[:,0])[0,1])
        rows.append(dict(carrier=b,named_r=r,feature_errors=int(np.sum((z[:,0]>b)!=y)),
                         max_reconstruction_error=float(np.max(np.abs(h-pred)))))
    return dict(input='256 uniformly spaced nonzero scalars from -1 to 1; Boolean label s>0',
                width=4,topk=2,named_decoder_weight=-1,results=rows)

# %% Non-symbolic input sensitivity measures
def _lens_pack(rows, offsets, d, width, topk):
    """Complete a predictive frame with actual original axes; its inverse reconstructs h."""
    if topk<d or width<2*d:raise ValueError('A signed frame needs topk >= d and width >= 2d')
    frame=[];bias=[]
    def add(row,b,minimum):
        length=np.linalg.norm(row)
        if length<1e-9:return False
        row=np.asarray(row)/length
        trial=np.asarray(frame+[row])
        if np.linalg.svd(trial,compute_uv=False)[-1]<minimum:return False
        frame.append(row);bias.append(b/length);return True
    for r,b in zip(rows,offsets):
        if len(frame)==d:break
        add(r,b,.04)
    retained=len(frame)
    while len(frame)<d:
        eye=np.eye(d)
        _,ss,v=np.linalg.svd(np.array(frame).reshape(-1,d),full_matrices=False)
        residual=np.sum((eye-(eye@v.T)@v)**2,axis=1)
        idx=int(residual.argmax())
        if not add(eye[idx],0.,1e-7):raise ArithmeticError('Failed to complete a signed feature frame.')
    A=np.asarray(frame);c=np.asarray(bias)
    model=bipolar_sae_from_basis(A.T,width,topk)
    model['e'][:d]=c;model['e'][d:2*d]=-c
    model['d']=(-model['P'][:,:d]@model['e'][:d]).astype(np.float32)
    return model,retained


def _lens_edges(x):
    loc={tuple(row):i for i,row in enumerate(x)}
    edges=[]
    for j in range(x.shape[1]):
        lo=[];hi=[]
        for i in np.flatnonzero(x[:,j]==0):
            row=x[i].copy();row[j]=1
            k=loc.get(tuple(row))
            if k is not None:
                lo.append(i);hi.append(k)
        edges.append((np.array(lo,int),np.array(hi,int)))
    return edges


def _lens_bank(h,x,y,orientation,mode,rng,edges):
    """Contrast witnessed endpoints with opposite decisions. Feature fits see only h."""
    n,d=h.shape
    mean=h.mean(0);scale=np.maximum(h.std(0),1e-6)
    a=np.column_stack(((h-mean)/scale,np.ones(n)))
    good=np.flatnonzero(y==orientation);bad=np.flatnonzero(y!=orientation)
    neg=a[bad]
    endpoints=[]
    for lo,hi in edges:
        for left,right in [(lo,hi),(hi,lo)]:
            pts=left[(y[left]==orientation)&(y[right]!=orientation)]
            if len(pts)>=2:endpoints.append(pts)
    seeds=[]
    if mode!='regions':
        seeds.extend(endpoints)
        for pts in endpoints:
            if len(pts)<8:continue
            for center in rng.choice(pts,min(4,len(pts)),replace=False):
                order=np.argsort(np.sum((a[pts,:d]-a[center,:d])**2,axis=1),kind='stable')
                seeds.append(pts[order[:max(3,len(pts)//2)]])
    if len(good):
        for center in rng.choice(good,min(18,len(good)),replace=False):
            order=np.argsort(np.sum((a[good,:d]-a[center,:d])**2,axis=1),kind='stable')
            for size in (5,13):
                seeds.append(good[order[:size]])
        seeds.append(good)
    if mode=='product_witness':
        return _lens_product_bank(h,x,seeds,a,mean,scale)
    coeff=[]
    for pts in seeds:
        pos=a[pts]; pg=pos.T@pos/len(pos);pr=pos.mean(0)
        reg=np.diag(np.r_[np.full(d,.008),.0002])
        active=np.ones(len(bad),bool)
        for step in range(5):
            sub=neg[active]
            w=np.linalg.solve(pg+1.7*sub.T@sub/max(1,len(bad))+reg,pr)
            if step in (0,4):coeff.append(w)
            # Squared one-sided negative loss. Positive witnesses have a unit target.
            active=neg@w>-.02
    if not coeff:
        return np.empty((d,0)),np.empty(0)
    coeff=np.column_stack(coeff)
    weights=coeff[:-1]/scale[:,None];biases=coeff[-1]-mean@weights
    # The offsets are in units of the fitted positive witness level.
    return (np.tile(weights,(1,3)),
            np.concatenate([biases-v for v in (-.10,.05,.20)]))


def _lens_product_bank(h,x,groups,design,mean,scale):
    """Fit soft product templates on data-derived groups of compatible crossing witnesses.

    Weight a bit by how nearly constant it is among witnesses. No candidate literal
    combinations are enumerated. Trace values train a rectified hidden-space unit.
    """
    d=h.shape[1];reg=np.diag(np.r_[np.full(d,.001),.00004])
    templates=[];seen=set()
    for pts in groups:
        if len(pts)<3:continue
        rate=x[pts].mean(0);unanimity=np.abs(2*rate-1)
        mismatch=(x!=(rate>=.5)[None,:]).astype(float)
        for cut in (.65,.9):
            influence=np.clip((unanimity-cut)/(1-cut),0,1)
            if (influence>.5).sum()<1 or influence.sum()>5.1:continue
            target=np.prod(1-influence*mismatch,axis=1)
            key=np.asarray(target*255,dtype=np.uint8).tobytes()
            if key not in seen and (target>.6).sum()>=4:
                seen.add(key);templates.append(target)
    if not templates:return np.empty((d,0)),np.empty(0)
    coeff=[]
    for target in templates:
        nonzero=target>.03
        if nonzero.all():continue
        pos=design[nonzero];pr=pos.T@target[nonzero]/len(pos);pg=pos.T@pos/len(pos)
        neg=design[~nonzero];active=np.ones(len(neg),bool)
        for step in range(5):
            sub=neg[active]
            w=np.linalg.solve(pg+2.*sub.T@sub/len(neg)+reg,pr)
            if step in (0,4):coeff.append(w)
            active=neg@w>0.
    if not coeff:return np.empty((d,0)),np.empty(0)
    coeff=np.column_stack(coeff)
    weights=coeff[:-1]/scale[:,None];biases=coeff[-1]-mean@weights
    return np.tile(weights,(1,3)),np.concatenate([biases-v for v in (-.12,0,.14)])


def _lens_choose(h,x,y,orientation,w,b,mode,edges):
    n,d=h.shape;raw=h@w+b;z=np.maximum(raw,0)
    if w.shape[1]==0:return [],[],np.empty((n,0))
    mask=raw>.44
    p=(y==orientation);freq=mask.mean(0)
    pos=mask&p[:,None]; neg=mask&~p[:,None]
    # Effective number of input bits to which the real-valued feature responds.
    infl=np.array([np.mean((z[i]-z[j])**2,axis=0) if len(i) else np.zeros(z.shape[1]) for i,j in edges])
    share=infl/np.maximum(infl.sum(0),1e-12)
    locality=1/np.maximum((share*share).sum(0),1e-10)
    # Within-state dispersion of the two amplitude levels.
    on=np.maximum(mask.sum(0),1);off=np.maximum(n-on,1)
    active_mean=np.sum(z*mask,axis=0)/on
    inactive_mean=np.sum(z*~mask,axis=0)/off
    noise=np.mean((z-np.where(mask,active_mean,inactive_mean))**2,axis=0)
    binarity=noise/np.maximum(z.var(0),1e-9)
    precision=(pos.sum(0)+.5)/(mask.sum(0)+1)
    covered=np.zeros(n,bool);selected=[];ranked=[];path=[];ws=[];bs=[]
    normw=w/np.maximum(np.linalg.norm(w,axis=0),1e-12)
    for _ in range(d-1):
        gain=np.sum(pos&~covered[:,None],axis=0)-2.5*np.sum(neg&~covered[:,None],axis=0)
        penalty=np.ones_like(precision)
        if mode in ('witness','product_witness','regions','locality'):
            penalty*=np.exp(-.68*np.clip(locality-1,0,9))
        if mode in ('witness','product_witness','regions','binarity'):
            penalty*=np.exp(-1.15*binarity)
        eligible=(freq>.035)&(freq<.72)&(precision>.74)&(gain>=2.5)
        if selected:
            q,_=np.linalg.qr(normw[:,selected],mode='reduced')
            eligible&=(1-((q.T@normw)**2).sum(0)>.03)
        score=np.where(eligible,gain*penalty,-np.inf)
        if not np.isfinite(score).any():break
        k=int(score.argmax());selected.append(k);covered|=mask[:,k]
        ws.append(w[:,k]);bs.append(b[k]);path.append(covered.copy())
        ranked.append(dict(index=k,effective_input_fanin=float(locality[k]),binarity=float(binarity[k]),
                           positive_precision=float(precision[k]),covered=int(np.sum(covered&p))))
    return ws,bs,ranked


def fit_hidden_lens(h_fit,bits_fit,out_fit,h_valid,bits_valid,out_valid,*,mode='witness',seed=0,
                    width=32,topk=8):
    """Learn a reversible SAE on the hidden states of one teacher using observed output crossings.

    Each binary input and output observation stays in its own partition. No symbolic terms
    are generated. A learned nonnegative feature is fitted near unit amplitude on local
    same-decision witnesses and near zero on opposite-decision examples. A greedy cover
    trades coverage against false positives, feature binarity and flip-specific influence.
    Independent validation selects the decision polarity and the number of features.
    """
    if mode not in ('witness','purity','locality','binarity','regions','product_witness'):raise ValueError('Unknown lens score')
    hf,hv=[np.asarray(u,float) for u in (h_fit,h_valid)]
    xf,xv=[np.asarray(u,int) for u in (bits_fit,bits_valid)]
    yf,yv=[np.asarray(u).reshape(-1) for u in (out_fit,out_valid)]
    if (hf.ndim!=2 or hv.ndim!=2 or hf.shape[1]!=hv.shape[1] or len(yf)!=len(hf) or len(yv)!=len(hv)
            or xf.ndim!=2 or xv.ndim!=2 or len(xf)!=len(hf) or len(xv)!=len(hv)
            or xf.shape[1]!=xv.shape[1] or not np.isin(np.r_[yf,yv],[0,1]).all()):raise ValueError('Invalid teacher observations')
    pairs=_lens_edges(xf);n=len(yf);d=hf.shape[1]
    best=None
    for side in (0,1):
        rng=np.random.default_rng(seed+side)
        w,b=_lens_bank(hf,xf,yf,side,mode,rng,pairs)
        ws,bs,ranked=_lens_choose(hf,xf,yf,side,w,b,mode,pairs)
        for k in range(0,len(ws)+1):
            if k:
                q=np.stack(ws[:k],axis=1);bq=np.array(bs[:k])
                fit=(hf@q+bq>.44).any(1);valid=(hv@q+bq>.44).any(1)
            else:
                fit=np.zeros(n,bool);valid=np.zeros(len(hv),bool)
            err=np.mean(valid!=(yv==side));train=np.mean(fit!=(yf==side))
            # A small price for each feature, larger for high-dimensional input influences.
            tax=.014*k+.0035*sum(v['effective_input_fanin'] for v in ranked[:k])
            loss=err+.22*train+tax
            if best is None or (loss,err,k)<best[0]:
                model,count=_lens_pack(ws[:k],bs[:k],d,width,topk)
                report=dict(mode=mode,orientation=side,selected_features=count,fit_cover_error=float(train),
                            validation_cover_error=float(err),criterion=float(loss),features=ranked[:k],
                            generator='soft product templates distilled on hidden states' if mode=='product_witness' else 'boundary witnesses and local hidden-state neighborhoods')
                best=((loss,err,k),model,report)
    return best[1],best[2]


def single_hidden_lens_models(h,raw,labels,fit,valid,seed):
    """Fit the frozen set of witness/projection alternatives using two disjoint splits."""
    results={}
    for mode in ('purity','binarity','locality','witness','regions','product_witness'):
        results[mode]=fit_hidden_lens(h[fit],raw[fit],labels[fit],h[valid],raw[valid],labels[valid],
                                      mode=mode,seed=seed)
    return results


def single_lens_control_models(h,raw,labels,fit,valid,seed):
    """Intervention on the training observables while keeping the physical network fixed.

    The fixed full-rank GF(2) transformation preserves all information in the observed
    inputs and changes which input perturbations count as one-bit changes. The shuffled
    control permutes outcomes independently within fitting and validation partitions.
    """
    raw=np.asarray(raw,dtype=np.uint8)
    if raw.shape[1]<2:raise ValueError('At least two raw coordinates required')
    rng=np.random.default_rng(seed+535927)
    matrix=np.eye(raw.shape[1],dtype=np.uint8)
    for _ in range(12*raw.shape[1]):
        i,j=rng.choice(raw.shape[1],2,replace=False)
        matrix[:,i]^=matrix[:,j]
    scrambled=(raw@matrix)%2
    out={}
    for name,x,yf,yv in [('xor_axes',scrambled,labels[fit],labels[valid]),
                         ('shuffled_outcomes',raw,rng.permutation(labels[fit]),rng.permutation(labels[valid]))]:
        p,m=fit_hidden_lens(h[fit],x[fit],yf,h[valid],x[valid],yv,mode='product_witness',seed=seed)
        m['input_transform']=matrix.tolist() if name=='xor_axes' else None
        out[name]=(p,m)
    return out


def _single_lens_control_job(spec):
    phase,family,index=spec
    c=make_single_sae_case(phase,family,index)
    h,x,y,fit,valid,test,seed=(c[k] for k in ('h','bits','out','fit','val','test','seed'))
    models=single_lens_control_models(h,x,y,fit,valid,seed)
    models['product_witness']=fit_hidden_lens(h[fit],x[fit],y[fit],h[valid],x[valid],y[valid],
                                              mode='product_witness',seed=seed)
    models['identity']=(bipolar_sae_from_basis(np.eye(h.shape[1]),32,8),{})
    w=c['w']
    methods={}
    for name,(p,meta) in models.items():
        codes=matched_sae_codes(h,p,8)
        restored=codes@p['P'].T+p['d']
        pred=(np.maximum(restored@w['W2'].T+w['b2'],0)@w['W3'].T+w['b3']).argmax(1)
        methods[name]=dict(alignment=float(_bc_alignment(codes,c['truth'],fit,test)),
            decision_flips_cube=int(np.sum(pred!=y)),cube_reconstruction_nrmse=float(np.sqrt(
                np.mean((restored-h)**2)/max(1e-12,np.var(h,axis=0).mean()))),fit=meta)
    return dict(phase=phase,family=family,case=index,seed=int(seed),methods=methods)


def run_single_lens_controls(workers=1,case_count=16):
    """Repeat the locked positive-witness method with input coordinates mixed or output pairings shuffled."""
    if case_count<1 or workers<1:raise ValueError('Positive number of cases and workers required')
    jobs=[('confirmation',f,i) for f in ('DNF','CNF') for i in range(case_count)]
    return dict(protocol=dict(input_intervention='A deterministic invertible product of GF(2) elementary column additions per teacher, applied only to inputs used to infer witnesses. Hidden states, endpoints, labels and audit fixed.',
                              label_intervention='Outcome permutation within fitting and validation splits separately. Actual labels used only after the model freezes for the audit.',
                              unit='An independently trained one-formula teacher; exact full-cube reconstruction decisions and test truth correlations.'),
                records=_single_sae_jobs(_single_lens_control_job,jobs,workers))

# %% Completion of a learned affine basis for the native matrix
def _single_decision(w):
    def classify(s):
        return (np.maximum(s,0)@w['W3'].T+w['b3']).argmax(1)
    return classify


def _single_affine_basis(rows, intercepts, width=32):
    """Construct an SAE computing positive and negative halves of an affine basis."""
    a=np.asarray(rows,dtype=np.float32)
    e=np.asarray(intercepts,dtype=np.float32)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or e.shape!=(len(a),) or width<2*len(a):
        raise ValueError('Provide a square basis, one intercept per row and at least 2d features.')
    p=bipolar_sae_from_basis(a.T,width,len(a))
    p['e'][:len(e)]=e
    p['e'][len(e):2*len(e)]=-e
    p['d']=(-p['P'][:,:len(e)].astype(float)@e).astype(np.float32)
    return p


def _single_native_packet(p,hfit,hval,w,epsilon=.25,margin=.8):
    _,msg,diag=train_native_rate_sae(hfit,hval,w['W2'],w['b2'],start=p,decision=_single_decision(w),
                epsilon=epsilon,calibration_factor=margin,topk=hfit.shape[1],rounds=0)
    return msg,diag


def _sample_basis_subsets(rng,pool_size,count,limit):
    """Sample distinct row subsets without materializing a large binomial catalogue."""
    from math import comb
    from itertools import combinations
    if count>pool_size or limit<=0:
        return []
    size=comb(pool_size,count)
    if size<=max(4096,2*limit):
        options=list(combinations(range(pool_size),count))
        return [options[j] for j in rng.permutation(size)[:limit]]
    chosen={}
    while len(chosen)<limit:
        chosen[tuple(sorted(rng.choice(pool_size,size=count,replace=False).tolist()))]=None
    return list(chosen)


def complete_fixed_feature_readout(model,named,hfit,hval,W,bias=None,decision=None,max_candidates=32,seed=0,epsilon=.25):
    """Price finite C for a frozen affine map while preserving prescribed SAE units.

    W maps hidden columns to native output rows. The initial signed-frame SAE and
    completions using rows from W or the original coordinates compete under the
    same per-row error constraints. An optional decision(head_values) callback adds
    the condition of unchanged decisions on both training and calibration samples.
    The returned list named maps the caller's prescribed feature order into the
    selected dictionary. The packet contains the actual finite coefficient payloads.
    """
    import numpy as np
    hfit,hval=np.asarray(hfit),np.asarray(hval)
    W=np.asarray(W,dtype=float)
    if hfit.ndim!=2 or hval.ndim!=2 or hval.shape[1]!=hfit.shape[1] or min(len(hfit),len(hval))<2:
        raise ValueError('Use at least two hidden states each for fitting and calibration.')
    d=hfit.shape[1];width=len(model['e'])
    if W.ndim!=2 or W.shape[1]!=d or not len(W):
        raise ValueError('W must be a nonempty output-by-hidden matrix.')
    bias=np.zeros(len(W)) if bias is None else np.asarray(bias,float)
    if bias.shape!=(len(W),) or not all(np.isfinite(a).all() for a in (hfit,hval,W,bias)):
        raise ValueError('Use finite activations and affine weights with one bias per output.')
    if not np.isfinite(epsilon) or epsilon<=0 or not isinstance(max_candidates,(int,np.integer)) or max_candidates<0:
        raise ValueError('Use a positive finite row tolerance and nonnegative candidate budget.')
    ids=np.asarray(named)
    if ids.ndim!=1 or ids.size and not np.issubdtype(ids.dtype,np.integer):
        raise ValueError('Named coordinates must be a list of integer SAE unit indices.')
    ids=ids.astype(int)
    if len(set(ids))!=len(ids) or len(ids)>d or np.any(ids<0) or np.any(ids>=width):
        raise ValueError('Named coordinates must be distinct valid SAE unit indices, at most d.')
    fixed=model['D'][ids].astype(float);offset=model['e'][ids].astype(float)
    candidates=[('original_completion',model)]
    rng=np.random.default_rng(seed)
    missing=d-len(ids)
    if missing:
        for label,bank in [('native_rows',W),('input_rows',np.eye(d))]:
            for subset in _sample_basis_subsets(rng,len(bank),missing,max_candidates):
                rows=np.vstack([fixed,bank[np.asarray(subset,int)]])
                if np.linalg.cond(rows)>1e4:continue
                trial=_single_affine_basis(rows,np.r_[offset,np.zeros(missing)],width)
                candidates.append((label+str(subset),trial))
    best=None
    for label,trial in candidates:
        _,packet,diag=train_native_rate_sae(hfit,hval,W,bias,start=trial,decision=decision,
                epsilon=epsilon,calibration_factor=.8,topk=d,rounds=0)
        rank=(not diag['fit_and_validation_passed'],diag['validation']['disagreements'],
              packet['bits'],diag['validation']['worst'])
        if best is None or rank<best[0]:
            best=(rank,label,trial,packet,diag)
    _,label,selected,packet,diag=best
    mapped=ids.tolist() if label=='original_completion' else list(range(len(ids)))
    return selected,packet,dict(choice=label,proposals=len(candidates),named=mapped,calibration=diag)

def complete_certificate_basis(p,named,hfit,hval,w,max_candidates=32,seed=0):
    # Keep the original binary-classifier signature.
    return complete_fixed_feature_readout(p,np.asarray(named,dtype=int),hfit,hval,w['W2'],w['b2'],
                                          decision=_single_decision(w),max_candidates=max_candidates,seed=seed)

# %% Held-out feature matching and packets
def _single_balance(y,pred):
    y=np.asarray(y,dtype=bool);pred=np.asarray(pred,dtype=bool)
    if not y.any() or y.all():
        return None
    return float(.5*(pred[y].mean()+(~pred[~y]).mean()))


def _single_feature_matching(z,truth,fit,test):
    """Choose distinct features and determine sign and threshold using fitting rows only."""
    from scipy.optimize import linear_sum_assignment
    def standardized(x,ids):
        v=x[ids]-x[ids].mean(0)
        return v/np.maximum(np.linalg.norm(v,axis=0),1e-12)
    z,truth=np.asarray(z,float),np.asarray(truth,bool)
    if z.ndim!=2 or z.shape[1]==0:
        return dict(alignment=0.,balanced_accuracy=.5,threshold_exact=0,clauses=truth.shape[1],details=[])
    match=standardized(z,fit).T@standardized(truth,fit)
    i,j=linear_sum_assignment(-np.abs(match))
    corr=standardized(z,test).T@standardized(truth,test)
    details=[]
    for unit,col in sorted(zip(i,j),key=lambda q:q[1]):
        sign=1. if match[unit,col]>=0 else -1.
        v=z[:,unit]*sign;t=truth[:,col]
        values=np.unique(v[fit])
        cuts=np.r_[-np.inf,(values[:-1]+values[1:])/2,np.inf]
        if np.any(t[fit]) and not np.all(t[fit]):
            decisions=v[fit,None]>cuts
            scores=.5*(decisions[t[fit]].mean(0)+(~decisions[~t[fit]]).mean(0))
            cut=cuts[np.argmax(scores)]
        else:
            cut=-np.inf if t[fit].all() else np.inf
        pred=v>cut
        details.append(dict(unit=int(unit),clause=int(col),r=float(sign*corr[unit,col]),
            balanced_accuracy=_single_balance(t[test],pred[test]),exact=bool(np.array_equal(pred[test],t[test])),
            full_errors=int(np.sum(pred!=t)),sign=sign,threshold=float(cut) if np.isfinite(cut) else str(cut)))
    count=truth.shape[1]
    return dict(alignment=float(sum(r['r'] for r in details)/count),
        balanced_accuracy=float((sum(r['balanced_accuracy'] if r['balanced_accuracy'] is not None else .5 for r in details)
                                  +.5*(count-len(details)))/count),
        threshold_exact=sum(r['exact'] for r in details),clauses=count,details=details)


def _single_measure(c,p,packet=None,diag=None,named=(),thresholds=None,orientation=1):
    h,w,tr,va,te=[c[k] for k in ('h','w','fit','val','test')]
    z=matched_sae_codes(h,p,8)
    rec=z@p['P'].T+p['d']
    expected=c['out'];decide=_single_decision(w)
    out=decide(rec@w['W2'].T+w['b2'])
    scales=(h[tr]@w['W2'].T+w['b2']).std(0)
    scales=np.where(scales>1e-12,scales,1.)
    hscale=max(np.sqrt(h[tr].var(0).mean()),1e-12)
    if packet is None:packet,diag=_single_native_packet(p,h[tr],h[va],w)
    cube=_matrix_eval(h,p,w['W2'],w['b2'],8,scales,hscale,decide,[packet],.25)[0]
    full_raw=(rec-h)@w['W2'].T
    evaluated=dict(features=_single_feature_matching(z,c['truth'],tr,te),
         cube_flips=int(np.sum(out!=expected)),cube_rec_nrmse=float(np.sqrt(np.mean((rec-h)**2))/hscale),
         cube_row_nrmse=float(np.max(np.sqrt(np.mean(full_raw**2,axis=0))/scales)),compressed_cube=cube,
         compressed_validation_pass=bool(diag['fit_and_validation_passed']),
         matrix_heads=[b.hex() for b in packet['heads']],model={k:np.asarray(p[k]).tolist() for k in ('D','e','P','d')})
    if len(named):
        named=np.array(named,int)
        evaluated['named']=_single_feature_matching(z[:,named],c['truth'],tr,te)
        index=np.array(named)
        # Removing named positive units while keeping every other coordinate fixed tests
        # their influence on the original teacher through the deployed decoder.
        removed=rec-z[:,index]@p['P'][:,index].T
        vv=decide(removed@w['W2'].T+w['b2'])
        evaluated['positive_unit_ablation_cube_flips']=int(np.sum(vv!=out))
        if thresholds is not None:
            active=np.any(z[:,named]>np.asarray(thresholds),axis=1)
            prediction=np.where(active,orientation,1-orientation)
            evaluated['named_gate']=dict(cube_flips=int(np.sum(prediction!=expected)),
                test_flips=int(np.sum(prediction[te]!=expected[te])),
                test_balanced_accuracy=_single_balance(expected[te],prediction[te]),
                test_accuracy=float((prediction[te]==expected[te]).mean()))
    return evaluated


def _single_oracle_separability(h,truth):
    """Post-hoc LP check: can any one affine threshold on this hidden cube realize the indicator?"""
    from scipy.optimize import linprog
    hs=(h-h.mean(0))/np.maximum(h.std(0),1e-10)
    design=np.column_stack((hs,np.ones(len(h))))
    audit=[]
    for col in np.asarray(truth).T:
        signs=np.where(col,1.,-1.)
        res=linprog(np.zeros(design.shape[1]),A_ub=-signs[:,None]*design,b_ub=-np.ones(len(h)),
                    bounds=[(None,None)]*design.shape[1],method='highs')
        if not res.success and res.status!=2:
            raise RuntimeError('Indeterminate affine threshold feasibility certificate')
        audit.append(bool(res.success and np.min(signs*(design@res.x))>.999))
    return audit

# %% Selective interventions on individual features
def _single_knockout_score(h,events,model,named,w,orientation,total_firing=None):
    """Compare original W's response to muting a positive SAE unit with Boolean term deletion."""
    x=np.asarray(h,float);events=np.asarray(events,bool)
    z=matched_sae_codes(x,model,x.shape[1])
    rec=z@model['P'].T+model['d']
    original=_single_decision(w)(rec@w['W2'].T+w['b2'])
    counts=events.sum(1) if total_firing is None else np.asarray(total_firing)
    scores=[]
    for j,u in enumerate(named):
        pred=_single_decision(w)((rec-z[:,u,None]*model['P'][:,u])@w['W2'].T+w['b2'])
        expected=events[:,j] & (counts==1) & (original==orientation)
        changed=pred!=original
        scores.append(dict(required=int(expected.sum()),correct_changes=int(np.sum(expected & changed)),
            stable=int((~expected).sum()),correct_stable=int(np.sum(~expected & ~changed))))
    n=sum(r['required'] for r in scores);v=sum(r['stable'] for r in scores)
    sens=sum(r['correct_changes'] for r in scores)/n if n else 0.
    spec=sum(r['correct_stable'] for r in scores)/v if v else 0.
    return dict(balanced=.5*(sens+spec),sensitivity=sens,specificity=spec,required=n,stable=v,by_term=scores)


def _deletion_frames(h,events,w,model,named,orientation,total_firing=None):
    """Fit the null-space part of decoder directions using the desired response to term deletion."""
    from scipy.linalg import null_space
    from scipy.optimize import minimize
    from scipy.special import expit
    x=np.asarray(h,float);events=np.asarray(events,bool);d=x.shape[1];ids=np.asarray(named,int);m=len(ids)
    counts=events.sum(1) if total_firing is None else np.asarray(total_firing)
    if m==0 or m>=d:return []
    a=np.asarray(model['D'][ids],float);a0=np.asarray(model['e'][ids],float)
    null=null_space(a)
    base=np.linalg.pinv(a)
    z=np.maximum(x@a.T+a0,0)
    native=np.asarray(w['W2'],float);bias=w['b2']
    contrast=w['W3'][1]-w['W3'][0];bias3=w['b3'][1]-w['b3'][0]
    raw=np.maximum(x@native.T+bias,0)@contrast+bias3
    teacher=(raw>0).astype(int)
    scale=max(1.,np.percentile(abs(raw),50)*.2)
    scale_h=max(np.sqrt(np.mean(x.var(0))),1e-5)
    variants=[[] for _ in range(3)]
    for j in range(m):
        target=teacher.copy()
        important=events[:,j] & (counts==1) & (teacher==orientation)
        target[important]=1-orientation
        signs=2*target-1
        wt=np.full(len(x),1./len(x))
        if important.any() and not important.all():
            wt=np.where(important,.5/important.sum(),.5/(~important).sum())
        act=z[:,j]
        reference=max(float(np.sqrt(np.mean(act**2))),1e-6)
        # Coefficients have units of hidden-state change per unit cue activation.
        unit=scale_h/reference;u0=base[:,j]
        for slot,penalty in enumerate((.5,.04,.003)):
            def objective(coeff):
                p=u0+unit*(null@coeff)
                middle=(x-act[:,None]*p)@native.T+bias
                pre=(np.maximum(middle,0)@contrast+bias3)/scale
                signed=signs*pre
                loss=sum(wt*np.logaddexp(0.,-signed))+.5*penalty*(coeff@coeff)
                input_grad=((middle>0)*contrast)@native
                grad=(wt*signs*expit(-signed)*act/scale)@input_grad@(null*unit)+penalty*coeff
                return loss,grad
            res=minimize(objective,np.zeros(null.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=80))
            variants[slot].append(u0+unit*null@res.x)
    result=[]
    for k,cols in enumerate(variants):
        for mix in (.4,1.):
            p=base*(1.-mix)+mix*np.column_stack(cols)
            dec=np.column_stack((p,null))
            if np.linalg.cond(dec)>1e4:continue
            enc=np.linalg.inv(dec);enc[:m]=a
            result.append((f'deletion_{k}_{mix}',_single_affine_basis(enc,np.r_[a0,np.zeros(d-m)],len(model['e']))))
    return result


def fit_deletion_sae(hfit,hval,evfit,evval,w,model,meta,orientation,seed=0):
    """Retain certificate units, then choose a decoder by targeted term-deletion fidelity and C length."""
    ids=meta['concept_ids']; cols=meta['target_indices']
    f=np.asarray(evfit,bool)[:,cols];v=np.asarray(evval,bool)[:,cols]
    c,msg,ci=complete_certificate_basis(model,ids,hfit,hval,w,seed=seed)
    choices=[('initial',model,ids,None,None),('rate_completion',c,ci['named'],msg,ci['calibration'])]
    nf,nv=np.asarray(evfit,bool).sum(1),np.asarray(evval,bool).sum(1)
    choices += [(name,p,list(range(len(ids))),None,None) for name,p in _deletion_frames(hfit,f,w,model,ids,orientation,nf)]
    best=None;records=[]
    for name,p,named,packet,diag in choices:
        if packet is None:packet,diag=_single_native_packet(p,hfit,hval,w)
        tr=_single_knockout_score(hfit,f,p,named,w,orientation,nf)
        va=_single_knockout_score(hval,v,p,named,w,orientation,nv)
        score=min(tr['balanced'],va['balanced'])
        # Primary objective first demands a .90 probe score on both splits; compare fallbacks openly.
        key=(not diag['fit_and_validation_passed'],score<.9,packet['bits'] if score>=.9 else -score,
             -score if score>=.9 else packet['bits'])
        records.append(dict(method=name,fit=tr['balanced'],validation=va['balanced'],bits=packet['bits']))
        if best is None or key<best[0]:best=(key,name,p,named,packet,diag)
    _,name,p,named,packet,diag=best
    return p,packet,dict(meta,concept_ids=list(named),completion=name,candidates=records),diag


def simplify_residual_readout(hfit,hval,w,model,meta,seed=0,proposals=16):
    """Change only the residual coordinates, preserving how erasing a named feature changes h.

    For each new frame the named encoder rows and named decoder columns are mathematically
    fixed. We rotate the other directions toward the residual contribution to W and allow
    a fitted constant offset on the residual axes. Track the realized intervention after rounding.
    """
    d=hfit.shape[1];m=len(meta['concept_ids']);r=d-m
    if meta['concept_ids']!=list(range(m)):
        raise ValueError('This transformation requires the named coordinates first in the signed frame.')
    init,init_diag=_single_native_packet(model,hfit,hval,w)
    best=((not init_diag['fit_and_validation_passed'],init['bits'],init_diag['validation']['worst']),
          model,init,init_diag,'initial')
    if r<=0:return best[1],best[2],best[3],best[4]
    a=model['D'][:d].astype(float);b=model['e'][:d].astype(float);pd=model['P'][:,:d].astype(float)
    rng=np.random.default_rng(seed)
    options=[('residual',np.eye(r))]
    for label,bank in [('teacher',w['W2']@pd[:,m:]),('inputs',pd[:,m:])]:
        for subset in _sample_basis_subsets(rng,len(bank),r,proposals):
            matrix=bank[list(subset)]
            if np.linalg.cond(matrix)<1.e4:options.append((label+str(subset),matrix))
    for label,t in options:
        linear=np.vstack((a[:m],t@a[m:]))
        if np.linalg.cond(linear)>1e4:continue
        offsets=np.r_[b[:m],t@b[m:]]
        hv=hfit@linear[m:].T+offsets[m:]
        for shift in (False,True):
            e=offsets.copy()
            if shift:e[m:]-=hv.min(0)-.10*hv.std(0)
            candidate=_single_affine_basis(linear,e,len(model['e']))
            packet,diag=_single_native_packet(candidate,hfit,hval,w)
            key=(not diag['fit_and_validation_passed'],packet['bits'],diag['validation']['worst'])
            if key<best[0]:best=(key,candidate,packet,diag,label+('_shift' if shift else ''))
    return best[1],best[2],best[3],best[4]


def _single_packet_deletion(h,events,model,named,w,orientation,packet,total_firing=None):
    """Score the actual finite deployed native-C readout before and after each feature removal."""
    z=matched_sae_codes(h,model,np.asarray(h).shape[1]);events=np.asarray(events,bool)
    decide=_single_decision(w)
    native=decide(h@w['W2'].T+w['b2']);raw=z@packet['coef'].T+packet['bias']
    counts=events.sum(1) if total_firing is None else np.asarray(total_firing)
    changed_count=0;required_count=0;preserved_count=0;stable_count=0
    overlapping=0;overlapping_preserved=0;active_stable=0;active_preserved=0
    for j,unit in enumerate(named):
        actual=decide(raw-z[:,unit,None]*packet['coef'][None,:,unit])
        needed=events[:,j] & (counts==1) & (native==orientation)
        changed=actual!=native
        redundant=events[:,j] & (counts>1) & (native==orientation)
        active=(z[:,unit]>0) & ~needed
        overlapping+=int(redundant.sum());overlapping_preserved+=int((redundant & ~changed).sum())
        active_stable+=int(active.sum());active_preserved+=int((active & ~changed).sum())
        required_count+=int(needed.sum());changed_count+=int((needed & changed).sum())
        stable_count+=int((~needed).sum());preserved_count+=int((~needed & ~changed).sum())
    sensitivity=changed_count/max(1,required_count);specificity=preserved_count/max(1,stable_count)
    return dict(balanced=.5*(sensitivity+specificity),sensitivity=sensitivity,specificity=specificity,
                required=required_count,stable=stable_count,correct_changes=changed_count,correct_stable=preserved_count,
                overlapping=overlapping,overlapping_preserved=overlapping_preserved,
                stable_while_firing=active_stable,stable_while_firing_preserved=active_preserved)

# %% Train a dictionary for one frozen classifier
def fit_single_network_sae(bits_fit,h_fit,bits_valid,h_valid,weights,*,mode='readout',seed=0,width=32,grammar='subcubes'):
    """Infer task-relevant predicates for one binary classifier and train a Top-K SAE on its h.

    bits contain one to ten named binary coordinates. Both teacher classes must occur on
    the labeled rows. h is the frozen hidden activation, and
    weights maps W2, b2, W3, b3 to the two remaining affine layers (with a ReLU between).
    Reconstruction is invertible with K=d and width>=2*d. Inference accepts h alone.
    Use readout for minimum searched C after learning the detectors. Use deletion when
    a named unit should implement the Boolean program's own term-deletion response.
    The operators grammar additionally permits a single signed threshold or parity of up to five inputs.
    A short raw rule or exact single-unit detector need not exist.
    """
    h,v=np.asarray(h_fit,float),np.asarray(h_valid,float)
    x,u=np.asarray(bits_fit),np.asarray(bits_valid)
    if mode not in ('readout','deletion') or h.ndim!=2 or v.ndim!=2 or not len(h) or not len(v) or h.shape[1]!=v.shape[1] or width<2*h.shape[1]:
        raise ValueError('Choose a supported mode, aligned hidden widths and width >= 2d.')
    if len(x)!=len(h) or len(u)!=len(v) or not np.isfinite(h).all() or not np.isfinite(v).all():
        raise ValueError('Supply finite hidden activations and corresponding raw inputs.')
    w={k:np.asarray(weights[k],float) for k in ('W2','b2','W3','b3')}
    if (w['W2'].ndim!=2 or w['W2'].shape[1]!=h.shape[1] or w['b2'].shape!=(len(w['W2']),)
        or w['W3'].shape!=(2,len(w['W2'])) or w['b3'].shape!=(2,) or not all(np.isfinite(a).all() for a in w.values())):
        raise ValueError('Supply binary frozen-network weights in output-by-input convention.')
    decide=_single_decision(w)
    yf=decide(h@w['W2'].T+w['b2']);yv=decide(v@w['W2'].T+w['b2'])
    if grammar=='subcubes':
        proposal=witness_proposals(x,yf,u,yv,np.vstack((x,u)))['mdl']
    elif grammar=='operators':
        proposal=operator_witness_proposal(x,yf,u,yv,np.vstack((x,u)))
    else:
        raise ValueError('Choose subcubes or operators as the input-rule language.')
    events=proposal['activations'];tf,tv=events[:len(h)],events[len(h):]
    p,meta=fit_certificate_sae(h,tf,v,tv,seed=seed,width=width,topk=h.shape[1])
    orientation=proposal['orientation']
    if mode=='readout':
        p,packet,info=complete_certificate_basis(p,meta['concept_ids'],h,v,w,seed=seed)
        meta=dict(meta,concept_ids=info['named'],completion=info['choice'])
        diag=info['calibration']
    else:
        p,packet,meta,diag=fit_deletion_sae(h,v,tf,tv,w,p,meta,orientation,seed)
        p,packet,diag,which=simplify_residual_readout(h,v,w,p,meta,seed=seed)
        meta=dict(meta,residual_completion=which)
    test=_single_knockout_score(v,tv[:,meta['target_indices']],p,meta['concept_ids'],w,orientation,total_firing=tv.sum(1))
    summaries=dict(mode=mode,topk=h.shape[1],orientation=orientation,terms=proposal['terms'],
        n_requested=events.shape[1],n_realized=len(meta['concept_ids']),detectors=meta,
        input_rule_bits=proposal['clause_bits'],affine_encoder_recipe_bits=2+32*(h.shape[1]**2+h.shape[1]),
        calibration=diag,validation_term_deletion=test)
    if grammar=='operators':summaries['input_rule']=proposal['input_rule']
    return p,packet,summaries

# %% Single-network experiment and controls
def _single_symbol_audit(c,proposal):
    truth=c['truth'].astype(bool);traces=proposal['activations'].astype(bool)
    exact=[]
    for v in truth.T:
        exact.append(any(np.array_equal(a,v) or np.array_equal(a,~v) for a in traces.T))
    return dict(terms=proposal['terms'],orientation=proposal['orientation'],
        cost=proposal['clause_bits'],clause_exact=sum(exact),total_clauses=len(exact),
        whole_teacher_errors=int(np.sum(proposal['prediction']!=c['out'])),
        heldout_errors=int(np.sum(proposal['prediction'][c['test']]!=c['out'][c['test']])),
        optima=proposal.get('optimal_covers_listed'),optima_complete=proposal.get('all_optima_enumerated'),
        literal_patterns_taken_from_all_optima=proposal.get('common_terms_among_listed'))


def _single_experiment_job(job):
    phase,family,i,include_lens=job
    c=make_single_sae_case(phase,family,i)
    return _single_experiment_case(c,include_lens)


def _single_experiment_case(c,include_lens):
    phase,family,i=c['phase'],c['family'],c['case']
    h,raw,w,labels,fit,va,te,seed=[c[k] for k in ('h','bits','w','out','fit','val','test','seed')]
    proposals=witness_proposals(raw[fit],labels[fit],raw[va],labels[va],raw,seed)
    scores={}
    syms={k:_single_symbol_audit(c,v) for k,v in proposals.items()}
    def save(name,p,meta=None,orientation=1,packet=None,diag=None):
        md={} if meta is None else meta
        scores[name]=_single_measure(c,p,packet,diag,md.get('concept_ids',()),md.get('thresholds'),orientation)
        if meta is not None:scores[name]['training']=meta
    identity=bipolar_sae_from_basis(np.eye(h.shape[1]),32,8)
    save('identity',identity)
    only_w,msg,info=complete_certificate_basis(identity,[],h[fit],h[va],w,seed=seed)
    save('native_only',only_w,packet=msg,diag=info['calibration'])
    rate_shift,ms,ds,_=simplify_residual_readout(h[fit],h[va],w,only_w,{'concept_ids':[]},seed=seed)
    save('native_shift',rate_shift,packet=ms,diag=ds)
    warm=train_matched_input_sae(h[fit],seed+12377,width=32,topk=8,steps=350)
    save('reconstruction',warm)
    # Comparator uses disjoint calibration neuron identities, as in the earlier readout-cost study.
    bank=h@w['W2'].T+w['b2']
    held,val_tasks,train=np.split(np.random.default_rng(seed+92351).permutation(8),[2,4])
    old,_=fit_simplicity_sae(h[fit],bank[np.ix_(fit,train)],h[va],bank[np.ix_(fit,val_tasks)],
                              bank[np.ix_(va,val_tasks)],start=warm,seed=seed+12377)
    save('rate_only',old)
    pp=proposals['mdl'];t=pp['activations'];orientation=pp['orientation']
    primary,meta=fit_certificate_sae(h[fit],t[fit],h[va],t[va],variant='hinge')
    save('certificate',primary,meta,orientation)
    optimized,msg,info=complete_certificate_basis(primary,meta['concept_ids'],h[fit],h[va],w,seed=seed)
    om=dict(meta,concept_ids=info['named'],completion=info['choice'],n_completions=info['proposals'])
    save('certificate_native',optimized,om,orientation,msg,info['calibration'])
    causal,cm,cm_meta,cd=fit_deletion_sae(h[fit],h[va],t[fit],t[va],w,primary,meta,orientation,seed)
    save('certificate_deletion',causal,cm_meta,orientation,cm,cd)
    compact,pm,pd,which=simplify_residual_readout(h[fit],h[va],w,causal,cm_meta,seed=seed)
    compact_meta=dict(cm_meta,residual_completion=which)
    save('certificate_deletion_compact',compact,compact_meta,orientation,pm,pd)
    for label,model,metadata in [('certificate',primary,meta),('certificate_native',optimized,om),
                                 ('certificate_deletion',causal,cm_meta),('certificate_deletion_compact',compact,compact_meta)]:
        cols=metadata['target_indices'];named=metadata['concept_ids']
        scores[label]['term_deletion_test']=_single_knockout_score(h[te],t[te][:,cols],model,named,w,orientation,total_firing=t[te].sum(1))
        r=scores[label];matrix=np.zeros((len(w['W2']),len(model['D'])));bias=np.zeros(len(matrix))
        for j,head in enumerate(r['matrix_heads']):
            idx,weights,bias[j]=rate_sae_decode_head(len(model['D']),bytes.fromhex(head))
            matrix[j,idx]=weights
        r['packet_deletion_test']=_single_packet_deletion(h[te],t[te][:,cols],model,named,w,orientation,
                                                          dict(coef=matrix,bias=bias),total_firing=t[te].sum(1))
    if include_lens:
        lens_models=single_hidden_lens_models(h,raw,labels,fit,va,seed)
        for name,(lp,lm) in lens_models.items():
            save('lens_'+name,lp)
            scores['lens_'+name]['lens_info']=lm
    for variant in ('linear','logistic'):
        model,meta=fit_certificate_sae(h[fit],t[fit],h[va],t[va],variant=variant)
        save('certificate_'+variant,model,meta,orientation)
    pf=proposals['fit_only'];v=pf['activations']
    model,meta=fit_certificate_sae(h[fit],v[fit],h[va],v[va])
    save('certificate_fit_only',model,meta,pf['orientation'])
    # Same numbers and co-occurrence of input predicates; shuffle their association to hidden states.
    rng=np.random.default_rng(seed+8317)
    model,meta=fit_certificate_sae(h[fit],t[rng.permutation(fit)],h[va],t[rng.permutation(va)])
    save('shuffled',model,meta,orientation)
    # Upper reference and full-truth LP are retrospective and never enter any candidate or selection rule.
    oracle=c['truth'].astype(float) if family=='DNF' else (1.-c['truth'])
    model,meta=fit_certificate_sae(h[fit],oracle[fit],h[va],oracle[va])
    save('supervised_reference',model,meta,int(family=='DNF'))
    return dict(phase=phase,family=family,case=i,seed=seed,formula=c['formula'],teacher_weights=w,
                affine_truth_separability=_single_oracle_separability(h,c['truth']),
                splits=[a.tolist() for a in (fit,va,te)],symbolic=syms,methods=scores)

# %% Logic stress tests beyond clause circuits
def _single_stress_report(h,model,packet,meta,events,orientation,weights,fit,test):
    """W fidelity, named gate and deployment deletion against the entire inferred program."""
    events=np.asarray(events,bool)
    z=matched_sae_codes(h,model,h.shape[1]);source=h@weights['W2'].T+weights['b2']
    row_scales=source[fit].std(0);row_scales=np.where(row_scales>1e-12,row_scales,1.)
    rec=z@model['P'].T+model['d']
    reconstructed=rec@weights['W2'].T+weights['b2'];sent=z@packet['coef'].T+packet['bias']
    decide=_single_decision(weights);teacher=decide(source);deployed=decide(sent)
    metadata=meta['detectors']
    names=np.array(metadata['concept_ids'],int);columns=np.array(metadata['target_indices'],int)
    gate=(z[:,names]>np.array(metadata['thresholds'])).any(1)
    needed=events.sum(1)==1
    changing=np.zeros((len(test),len(names)),bool);expected=np.zeros_like(changing)
    for j,(unit,col) in enumerate(zip(names,columns)):
        erased=sent[test]-z[test,unit,None]*packet['coef'][None,:,unit]
        changing[:,j]=decide(erased)!=teacher[test]
        expected[:,j]=needed[test] & events[test,col] & (teacher[test]==orientation)
    pos=int(expected.sum());neg=int((~expected).sum());tp=int(np.sum(changing & expected));tn=int(np.sum(~changing & ~expected))
    rms=float(np.max(np.sqrt(np.mean(((source-sent)/row_scales)**2,axis=0))))
    flips=int(np.sum(deployed!=teacher))
    return dict(concept_ids=names.tolist(),realized_target_indices=columns.tolist(),
                compressed_C_bits=int(packet['bits']),n_realized=len(names),n_requested=events.shape[1],
                reconstructed_W_cube_flips=int(np.sum(decide(reconstructed)!=teacher)),
                reconstructed_W_cube_worst_nrmse=float(np.max(np.sqrt(np.mean(((reconstructed-source)/row_scales)**2,axis=0)))),
                compressed_cube_flips=flips,compressed_cube_worst_nrmse=rms,
                compressed_cube_pass=bool(flips==0 and rms<=.25),compressed_test_flips=int(np.sum(deployed[test]!=teacher[test])),
                named_gate_test_accuracy=float(np.mean(np.where(gate[test],orientation,1-orientation)==teacher[test])),
                test_deletion=dict(true_positive=tp,required=pos,true_negative=tn,stable=neg,
                    sensitivity=tp/pos if pos else None,specificity=tn/neg if neg else None))


def _single_stress_job(job):
    task,index,base=job
    families=['parity3','majority3','majority5','multiplexer4']
    seed=base+1787*families.index(task)+59*index
    rng=np.random.default_rng(seed);x=((np.arange(256)[:,None]>>np.arange(8))&1)
    order=rng.permutation(8);neg=rng.integers(0,2,size=8)
    bits=x[:,order]^neg
    if task=='parity3':y=bits[:,:3].sum(1)%2
    elif task=='majority3':y=(bits[:,:3].sum(1)>=2).astype(int)
    elif task=='majority5':y=(bits[:,:5].sum(1)>=3).astype(int)
    else:y=bits[np.arange(len(bits)),2+2*bits[:,0]+bits[:,1]]
    rec=dict(task=task,case=index,seed=seed,permutation=order.tolist(),inversions=neg.tolist())
    try:
        w,ex,teacher_seed,_=_tc_fit_network(1.5*x,y,seed+220951)
    except RuntimeError as exc:
        return dict(rec,trained=False,reason=str(exc))
    h=ex['h1'];decoded=ex['logits'].argmax(1)
    rec.update(trained=True,teacher_seed=int(teacher_seed),teacher_cube_accuracy=float(np.mean(decoded==y)))
    if not np.array_equal(decoded,y):raise ArithmeticError('The stress teacher must represent its truth table')
    tr,va,te=np.split(np.random.default_rng(seed+417).permutation(256),[128,192])
    rec['methods']={}
    rec['splits']=[k.tolist() for k in (tr,va,te)]
    identity=bipolar_sae_from_basis(np.eye(h.shape[1]),32,8)
    identity_packet,_=_single_native_packet(identity,h[tr],h[va],w)
    rec['identity_C_bits']=identity_packet['bits']
    rec['identity_compressed_cube_flips']=int(np.sum(_single_decision(w)(
        matched_sae_codes(h,identity,8)@identity_packet['coef'].T+identity_packet['bias'])!=decoded))
    for mode in ('readout','deletion'):
        p,packet,meta=fit_single_network_sae(x[tr],h[tr],x[va],h[va],w,mode=mode,seed=seed)
        terms=meta['terms'];orientation=meta['orientation']
        events=np.column_stack([np.all(x[:,np.abs(t)-1]==(np.asarray(t)>0),axis=1) for t in terms])
        raw_program=np.where(events.any(1),orientation,1-orientation)
        rec['methods'][mode]=_single_stress_report(h,p,packet,meta,events,orientation,w,tr,te)
        rec.update(terms=terms,orientation=orientation,rule_bits=int(meta['input_rule_bits']),
                   symbolic_cube_errors=int(np.sum(raw_program!=decoded)),
                   symbolic_holdout_errors=int(np.sum(raw_program[te]!=decoded[te])))
    return rec


def run_single_sae_stress_cases(workers=1,repetitions=3,seed=964711):
    """Fit ordinary learned classifiers on independently signed parity, majority and mux tasks.

    Predicates inferred by the SAE receive no privileged semantic status for these tasks.
    Deletion is relative to the inferred subcube program. All inferred terms determine
    whether a retained feature was the unique active term, including any discarded terms.
    """
    if repetitions<1:raise ValueError('At least one case per family is required.')
    jobs=[(kind,i,seed) for kind in ('parity3','majority3','majority5','multiplexer4') for i in range(repetitions)]
    rows=_single_sae_jobs(_single_stress_job,jobs,workers)
    return dict(protocol=dict(repetitions=repetitions,seed=seed,raw_dim=8,
        hidden_architecture='8-8 ReLU teacher trained on all 256 decisions; only exact learned teachers enter the SAE tests',
        sae='Width 32, Top-8. 128 fit / 64 validation / 64 unseen. Same public fit_single_network_sae API and budgets.',
        interpretation='No ground-truth clause labels. Deleting an inferred term refers to a particular finite predicate cover, not a native XOR, majority or mux gate.'),records=rows)

# %% Held-out tests on measured attributes
def run_single_sae_measured_case(seed=33721,fold=0):
    """A frozen ReLU diagnosis classifier on six binary measured cell-image attributes.

    An independent patient subset defines the medians. Remaining patients are partitioned
    by their entire binary pattern, so neither patients nor observed assignments overlap
    between fitting, validation and final testing. Both SAE modes use the same teacher.
    """
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import StratifiedGroupKFold, train_test_split
    from sklearn.neural_network import MLPClassifier
    if not 0<=fold<5:raise ValueError('fold must be between 0 and 4')
    data=load_breast_cancer()
    names=['mean radius','mean texture','mean smoothness','mean concave points','mean symmetry','mean fractal dimension']
    idx=[list(data.feature_names).index(name) for name in names]
    obs=data.data[:,idx]
    y=(data.target==0).astype(int)
    preprocess,rest=train_test_split(np.arange(len(y)),train_size=.2,random_state=seed,stratify=y)
    cuts=np.median(obs[preprocess],axis=0)
    bits=(obs>cuts).astype(int)
    groups=bits@(1<<np.arange(len(names)))
    sh=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed+1)
    folds=[np.sort(rest[group]) for _,group in sh.split(obs[rest],y[rest],groups=groups[rest])]
    test=folds[fold];val=folds[(fold+1)%5];fit=np.sort(np.concatenate([folds[(fold+k)%5] for k in (2,3,4)]))
    for a,b in [(fit,val),(val,test),(fit,test)]:
        if np.intersect1d(groups[a],groups[b]).size:raise ArithmeticError('Input assignments overlap')
    clf=MLPClassifier(hidden_layer_sizes=(8,8),activation='relu',solver='lbfgs',alpha=1.,
                      random_state=seed+2,max_iter=1000).fit(bits[fit],y[fit])
    # The project expects two logits; centering the single binary logit preserves its decision.
    last=clf.coefs_[2].reshape(-1);c=clf.intercepts_[2][0]
    w=dict(W1=clf.coefs_[0].T,b1=clf.intercepts_[0],W2=clf.coefs_[1].T,b2=clf.intercepts_[1],
           W3=np.stack((-last/2,last/2)),b3=np.asarray([-c/2,c/2]))
    h=np.maximum(bits@w['W1'].T+w['b1'],0)
    ref=h@w['W2'].T+w['b2'];decide=_single_decision(w);teacher=decide(ref)
    if not np.array_equal(teacher,clf.predict(bits)):raise ArithmeticError('Exported teacher changed its prediction.')
    norm=ref[fit].std(0);norm=np.where(norm>1e-12,norm,1.)
    def matched_accuracy(a,b):
        accuracy=float(np.mean(a==b))
        recall=[float(np.mean(b[a==j]==j)) for j in np.unique(a)]
        return dict(accuracy=accuracy,balanced_accuracy=float(np.mean(recall)),errors=int(np.sum(a!=b)))
    def score_knockouts(code,coef,intercept,events,named,cols,side,eligible):
        raw=code@coef.T+intercept
        correct_change=required=stable=correct_stable=0;bt=[]
        for unit,j in zip(named,cols):
            expected_events=events.copy();expected_events[:,j]=False
            ideal=np.where(expected_events.any(1),side,1-side)
            changed=ideal!=teacher[test]
            actual=decide(raw-code[:,[unit]]@coef[:,[unit]].T)
            needed=changed&eligible;invariant=~changed&eligible
            cc=int(np.sum(needed&(actual==ideal)));nn=int(needed.sum())
            cs=int(np.sum(invariant&(actual==ideal)));ss=int(invariant.sum())
            bt.append(dict(term=int(j),unit=int(unit),required=nn,correct_changes=cc,
                           stable=ss,correct_stable=cs))
            required+=nn;correct_change+=cc;stable+=ss;correct_stable+=cs
        sens=correct_change/required if required else None
        spec=correct_stable/stable if stable else None
        return dict(included_patients=int(eligible.sum()),tested_patients=int(len(test)),
                sensitivity=sens,specificity=spec,balanced_accuracy=(sens+spec)/2 if sens is not None and spec is not None else None,
                required=required,correct_changes=correct_change,stable=stable,correct_stable=correct_stable,per_term=bt)
    modes={}
    for mode in ('readout','deletion'):
        model,packet,meta=fit_single_network_sae(bits[fit],h[fit],bits[val],h[val],w,mode=mode,seed=seed+3)
        z=matched_sae_codes(h[test],model,8)
        restored=z@model['P'].T+model['d']
        decoded=apply_rate_sae_readout(model,h[test],packet['heads'],topk=8)
        pred=decide(decoded);sense=meta['orientation']
        terms=meta['terms']
        events=np.column_stack([np.column_stack([bits[test,abs(j)-1]==int(j>0) for j in t]).all(1) for t in terms])
        initial=np.where(events.any(1),sense,1-sense)
        agree=(initial==teacher[test])&(pred==teacher[test])
        diag=meta['detectors']
        after=score_knockouts(z,packet['coef'],packet['bias'],events,diag['concept_ids'],diag['target_indices'],sense,agree)
        # Equal weight for each test assignment isolates repeated-patient multiplicities.
        unique_test=np.zeros(len(test),dtype=bool)
        unique_test[np.unique(groups[test],return_index=True)[1]]=True
        unique_after=score_knockouts(z,packet['coef'],packet['bias'],events,diag['concept_ids'],
                                    diag['target_indices'],sense,agree&unique_test)
        unique_after['included_assignments']=unique_after.pop('included_patients')
        unique_after['tested_assignments']=int(unique_test.sum())
        unique_after.pop('tested_patients')
        lengths=[rate_sae_head_bits(z.shape[1],len(rate_sae_decode_head(z.shape[1],head)[0])) for head in packet['heads']]
        if sum(lengths)!=packet['bits']:raise ArithmeticError('Finite packet length mismatch')
        modes[mode]=dict(terms=terms,orientation=sense,realized=meta['n_realized'],requested=meta['n_requested'],
            test_rule_agreement=matched_accuracy(teacher[test],initial),input_rule_bits=meta['input_rule_bits'],
            encoder_recipe_bits=meta['affine_encoder_recipe_bits'],native_readout_bits=packet['bits'],
            reconstruction_decision_flips=int(np.sum(decide(restored@w['W2'].T+w['b2'])!=teacher[test])),
            reconstruction_nrmse=float(np.sqrt(np.mean((h[test]-restored)**2)/np.var(h[fit],axis=0).mean())),
            compressed_test_decision_agreement=matched_accuracy(teacher[test],pred),
            compressed_test_worst_row_nrmse=float(np.max(np.sqrt(np.mean((decoded-ref[test])**2,axis=0))/norm)),
            calibration_passed=bool(meta['calibration']['fit_and_validation_passed']),
            compressed_targeted_deletion=after,equal_assignment_deletion=unique_after,head_packets_hex=[s.hex() for s in packet['heads']],
            detector_ids=diag['concept_ids'],detector_target_indices=diag['target_indices'],
            model={k:v.tolist() for k,v in model.items()})
    partition=lambda i:dict(rows=i.tolist(),patients=len(i),binary_patterns=len(np.unique(groups[i])),
                             malignant_patients=int(y[i].sum()))
    return dict(dataset='Wisconsin Diagnostic Breast Cancer, bundled scikit-learn observations',
        seed=int(seed),fold=int(fold),attributes=names,thresholds=cuts.tolist(),
        protocol='Median thresholds fitted to an independent 20% patient subset only. Three of five assignment-grouped, diagnosis-stratified folds fit the frozen teacher and SAE; one validates the SAE and one tests both. Teacher accuracy is relative to recorded diagnosis. Interventions test the inferred raw rule on test patients where both it and the compressed, unmuted teacher agree with the original teacher. There is no clinical clause ground truth.',
        preprocessing=partition(preprocess),fit=partition(fit),validation=partition(val),test=partition(test),
        teacher_fit_accuracy_vs_labels=matched_accuracy(y[fit],teacher[fit]),
        teacher_test_accuracy_vs_labels=matched_accuracy(y[test],teacher[test]),
        teacher_weights={k:v.tolist() for k,v in w.items()},modes=modes)

# %% Compact threshold and parity descriptions
def operator_witness_events(bits,metadata):
    """Evaluate a stored subcube cover or a single bounded signed-count/parity rule."""
    import numpy as np
    x=np.asarray(bits)
    _witness_ids(x)
    x=x.astype(np.int64,copy=False)
    spec=metadata.get('input_rule',metadata)
    if 'kind' not in spec:  # Ordinary fit_single_network_sae metadata.
        spec=dict(kind='cover',terms=metadata['terms'])
    if spec['kind']=='cover':
        return np.column_stack([np.all(x[:,np.abs(u)-1]==(np.asarray(u)>0),axis=1) for u in spec['terms']]).astype(bool)
    if spec['kind']=='threshold':
        t=np.asarray(spec['literals'],int)
        count=(x[:,np.abs(t)-1]==(t>0)).sum(axis=1)
        answer=count>=int(spec['threshold'])
    elif spec['kind']=='parity':
        answer=(x[:,np.asarray(spec['variables'],int)-1].sum(axis=1)%2)^int(spec['parity_offset'])
    else:
        raise ValueError('Unknown Boolean operator')
    return np.asarray(answer,dtype=bool)[:,None]


def operator_witness_proposal(bits_fit,decision_fit,bits_valid,decision_valid,bits_all):
    """Choose the shortest exact input rule from an extended finite language on labeled rows.

    Conditional on the dimension, two bits indicate cover, k-of-n, or parity. Covers use
    the same code as witness_proposals. Primitive supports use a fixed-width arity index
    (up to five), followed by the combinatorial support rank. A signed threshold also
    uses one sign bit per variable and a bounded threshold index. Parity needs one
    complement bit. An entire-output primitive is a label-equivalent feature.
    """
    import numpy as np
    from itertools import combinations,product
    from math import comb
    cover=witness_proposals(bits_fit,decision_fit,bits_valid,decision_valid,bits_all)['mdl']
    x=np.vstack((bits_fit,bits_valid)).astype(int)
    y=np.r_[decision_fit,decision_valid].astype(bool)
    dimension=x.shape[1];max_arity=min(5,dimension)
    chosen=(cover['clause_bits']+2,0)
    winner=dict(kind='cover',terms=cover['terms'])
    for arity in range(1,max_arity+1):
        support_bits=(comb(dimension,arity)-1).bit_length()
        header=2+(max_arity-1).bit_length()+support_bits
        parity_cost=header+1
        thresh_cost=header+arity+(arity-1).bit_length()
        if min(parity_cost,thresh_cost)>chosen[0]: continue
        signs=np.asarray(list(product((False,True),repeat=arity)))
        for variables in combinations(range(dimension),arity):
            sub=x[:,variables];names=np.array(variables)+1
            if (parity_cost,2)<chosen:
                parity=sub.sum(axis=1)%2
                offset=int(y[0])^int(parity[0])
                if np.array_equal(parity^offset,y):
                    chosen=(parity_cost,2);winner=dict(kind='parity',variables=names.tolist(),parity_offset=offset)
            if (thresh_cost,1)<chosen:
                votes=(sub[:,None,:]==signs[None,:,:]).sum(2)
                high=votes[y].min(0);low=votes[~y].max(0)
                valid=np.flatnonzero(high>low)
                if len(valid):
                    j=int(valid[0]);q=int(low[j])+1
                    chosen=(thresh_cost,1)
                    winner=dict(kind='threshold',literals=np.where(signs[j],names,-names).tolist(),threshold=q)
    if winner['kind']=='cover':
        return dict(cover,input_rule=winner,clause_bits=chosen[0])
    events=operator_witness_events(bits_all,winner)
    return dict(input_rule=winner,clause_bits=chosen[0],orientation=1,terms=None,activations=events,
                prediction=events[:,0].astype(int))


def fit_operator_sae(bits_fit,h_fit,bits_valid,h_valid,weights,*,mode='deletion',seed=0,width=32):
    """Fit the same frozen-network SAE using the extended input-rule language."""
    return fit_single_network_sae(bits_fit,h_fit,bits_valid,h_valid,weights,
                                  mode=mode,seed=seed,width=width,grammar='operators')


def _single_operator_job(job):
    family,i,base=job
    ids=['parity3','majority3','majority5','multiplexer4']
    seed=base+1787*ids.index(family)+59*i
    rng=np.random.default_rng(seed);x=((np.arange(256)[:,None]>>np.arange(8)) & 1)
    perm=rng.permutation(8);neg=rng.integers(0,2,size=8);bits=x[:,perm]^neg
    if family=='multiplexer4':
        y=bits[np.arange(len(x)),2+2*bits[:,0]+bits[:,1]]
    elif family=='parity3':
        y=bits[:,:3].sum(1)%2
    else:
        d=3 if family=='majority3' else 5
        y=bits[:,:d].sum(1)>d//2
    gen={'seed':seed,'family':family,'case':i,'permutation':perm.tolist(),'raw_inversions':neg.tolist()}
    try:
        w,ex,teacher_seed,_=_tc_fit_network(1.5*x,y.astype(int),seed+220951)
    except RuntimeError as e:
        return dict(gen,trained=False,reason=str(e))
    h=ex['h1'];teacher=ex['logits'].argmax(1)
    if not np.array_equal(y,teacher):raise RuntimeError('Teacher did not implement the intended function')
    tr,va,te=np.split(np.random.default_rng(seed+417).permutation(256),[128,192])
    rows={}
    for grammar in ['subcubes','operators']:
        p,msg,meta=fit_single_network_sae(x[tr],h[tr],x[va],h[va],w,grammar=grammar,mode='deletion',seed=seed)
        events=operator_witness_events(x,meta)
        rule=meta.get('input_rule',dict(kind='cover',terms=meta['terms']))
        pred=np.where(events.any(1),meta['orientation'],1-meta['orientation'])
        q=_single_stress_report(h,p,msg,meta,events,meta['orientation'],w,tr,te)
        rows[grammar]=dict(q,raw_rule=rule,raw_rule_bits=meta['input_rule_bits'],
            raw_only_cube_errors=int(np.sum(pred!=teacher)),raw_only_test_errors=int(np.sum(pred[te]!=teacher[te])),
            raw_gate_fires_on_entire_positive_class=bool(events.shape[1]==1 and np.array_equal(events[:,0],teacher)))
    return dict(gen,teacher_seed=teacher_seed,trained=True,methods=rows)


def run_operator_sae_study(workers=1,repetitions=3,seed=1793101):
    """Run a locked matched grammar comparison on fresh exact teachers and input partitions."""
    if repetitions<1 or workers<1:raise ValueError('Use positive repetitions and workers')
    jobs=[(f,i,seed) for f in ('parity3','majority3','majority5','multiplexer4') for i in range(repetitions)]
    return dict(protocol=dict(seed=seed,repetitions=repetitions,shapes=[128,64,64],mode='deletion',
               declared_code='Two bits to tag the family of rule. Send an ordinary exact subcube cover (its original cost plus two), or a size in 1..5, support rank, and either sign bits and a threshold in 1..arity, or one parity complement bit.',
               interpretation='Primitive labels can equal the entire teacher decision. Erasing the single learned detector is an output-level intervention. The subcube arm deletes individual alternative sufficient terms. Their sensitivities answer different questions.'),
                records=_single_sae_jobs(_single_operator_job,jobs,workers))

# %% Run the complete study
def run_single_sae_study(output='Single_network_SAE_results.zip',workers=1,archives=None):
    """Repeat all synthetic studies and, when given four source packs, the original frozen networks."""
    import tempfile,platform
    from importlib.metadata import version
    output=Path(output)
    if workers<1:raise ValueError('workers must be positive')
    if archives is not None and (len(archives)!=4 or any(f is None or not Path(f).is_file() or Path(f).resolve()==output.resolve() for f in archives)):
        raise ValueError('Use four existing distinct-from-output archives or omit archives altogether.')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent,delete=False) as file: tmp=Path(file.name)
    try:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            def write(name,obj):
                z.writestr(name+'.json',json.dumps(obj,default=serial,allow_nan=False))
            write('protocol',dict(python=platform.python_version(),packages={p:version(p) for p in
                ('numpy','scipy','scikit-learn','matplotlib','threadpoolctl','joblib')},architecture='8D post-ReLU teacher states; SAE 32 slots, Top-8',
                data=dict(development=24,confirmation=32,replication=24,archived=7 if archives else 0),
                splits=[128,64,64],rows_per_truth_table=256,
                knowledge='Both outer polarities tried. No family, clause labels or clause count used to optimize unsupervised or certificate models. Raw input coordinates and teacher decisions are available.',
                frozen='Functional certificate/hidden detector and cheap native completion fixed before confirmation. Deletion-preserving completion developed after examining a weak knockout response, then replicated on a third fresh group.',
                score='Matching uses fitting examples only; held-out feature correlation and balanced threshold accuracy tested on 64 untouched inputs. Eligible compressed C must reproduce all full-cube decisions and every W2 row to normalized RMSE .25. Training/calibration margin .20.',
                deletion='Delete exactly one positive code coordinate, keeping the others fixed. Only when its inferred certificate is the sole witness for the original decision is a flip desired. Report sensitivity and specificity separately; interventions are in model coordinates.',
                finite_cost='C bits are conditional on encoder, shared dimensions/gate and finite binary32 sparse-row code. A stored invertible affine basis costs 2+32(d²+d) bits; implicit identity costs 2. Readout packet diagnostic also tests the actual stored sparse coefficients after deletion.',
                nulls='Shuffled inferred traces, shuffled decisions and reversibly mixed raw bits; offline supervised reference and LP see answer key after main models freeze.'))
            for phase,n in [('development',12),('confirmation',16),('replication',12)]:
                rows=_single_sae_jobs(_single_experiment_job,[(phase,f,i,True) for f in ('DNF','CNF') for i in range(n)],workers)
                write(phase,rows)
            if archives:
                write('archived',_single_sae_jobs(_single_archived_job,single_sae_archived_cases(*archives),workers))
            write('witness_diagnostics',run_witness_diagnostics(workers=workers))
            write('probe_bounds',dict(bounds=run_certificate_probe_bounds(workers=workers),correlation_control=certificate_correlation_control()))
            write('coordinate_controls',run_single_lens_controls(workers=workers))
            write('stress_cases',run_single_sae_stress_cases(workers=workers))
            write('measured_cases',[run_single_sae_measured_case(fold=i) for i in range(5)])
            write('operator_comparison',run_operator_sae_study(workers=workers))
        tmp.replace(output)
    finally:tmp.unlink(missing_ok=True)
    return output

# %% Plot single-network measurements
def plot_single_sae_study(result_zip,output):
    """Render matched clause recovery and single-term deletion fidelity from frozen results."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import PercentFormatter
    with zipfile.ZipFile(result_zip) as archive:
        phases=[(key,label,json.loads(archive.read(key+'.json'))) for key,label in
                [('confirmation','32 new networks'),('replication','24 further networks'),('archived','7 project networks')]
                if key+'.json' in archive.namelist()]
    fig=Figure(figsize=(11.5,5.6),facecolor='white')
    FigureCanvasAgg(fig)
    fig.text(.055,.94,'Does the network use the clause feature?',fontsize=23,fontweight='bold',color='#173546')
    fig.text(.055,.855,'The same clause detectors can support very different responses when a feature is removed.',
             fontsize=11,color='#43606b')
    a,b=fig.subplots(1,2,gridspec_kw={'width_ratios':[1,1.18]})
    fig.subplots_adjust(left=.17,right=.97,top=.70,bottom=.28,wspace=.48)
    teal='#00766c';gray='#647987';purple='#784999';dark='#193747'
    for ax in (a,b):
        for s in ax.spines.values():s.set_visible(False)
        ax.grid(axis='x',color='#dce5e8');ax.set_axisbelow(True)
        ax.tick_params(length=0,labelcolor=dark,labelsize=10)
    a.set_title('Held-out feature–clause correlation',fontsize=12,color=dark,weight='bold',loc='left',pad=17)
    for k,(_,label,rows) in enumerate(phases):
        iq=np.mean([r['methods']['identity']['features']['alignment'] for r in rows])
        cq=np.mean([r['methods']['certificate_deletion_compact']['named']['alignment'] for r in rows])
        a.plot([iq,cq],[k,k],color='#a2bdbd',lw=2.8)
        for x,color in [(iq,gray),(cq,teal)]:
            a.scatter(x,k,color=color,s=64,zorder=3)
            a.text(x,k-.18,f'{x:.2f}',color=color,ha='center',fontsize=10)
    a.set_xlim(.60,.97);a.set_xticks([.6,.7,.8,.9]);a.set_yticks(range(len(phases)),[i[1] for i in phases]);a.set_ylim(len(phases)-.45,-.48)
    from matplotlib.lines import Line2D
    handles=[Line2D([0],[0],linestyle='',marker='o',color=c,label=name) for c,name in
             [(gray,'Original features'),(teal,'Named SAE features')]]
    a.legend(handles=handles,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,fontsize=9,handletextpad=.25,columnspacing=.9)
    rows=next(r for k,_,r in phases if k=='replication')
    b.set_title('Term deletion on the 24 further networks',fontsize=12,color=dark,weight='bold',loc='left',pad=17)
    for i,method in enumerate(('certificate_native','certificate_deletion_compact')):
        rr=[x['methods'][method]['packet_deletion_test'] for x in rows]
        for j,(n,d,col) in enumerate([('correct_changes','required',purple),('correct_stable','stable',teal)]):
            val=sum(r[n] for r in rr)/max(1,sum(r[d] for r in rr))
            y=i+.16*j
            b.barh(y,val,height=.14,color=col,alpha=.95)
            b.text(min(val+.017,1.02),y,f'{100*val:.1f}%',color=dark,va='center',fontsize=10)
    b.set_yticks([.08,1.08],['Short readout','Deletion-trained']);b.set_ylim(1.7,-.53);b.set_xlim(0,1.19)
    b.set_xticks([0,.25,.50,.75,1]);b.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    b.legend(handles=[Line2D([0],[0],lw=6,color=c,label=s) for c,s in
        [(purple,'Required flips'),(teal,'Required stays')]],loc='upper center',bbox_to_anchor=(.47,-.14),ncol=2,frameon=False,fontsize=9)
    fig.text(.055,.073,'Each dictionary has 32 slots, with at most 8 active. The original and deletion-trained networks agree on every unmodified input.',
             color='#486270',fontsize=10)
    fig.text(.055,.029,'A flip is required when the erased feature represents the only firing inferred clause event.',
             color='#486270',fontsize=9)
    output=Path(output);output.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(output,dpi=170,facecolor='white')
    return output

# %% General feature study / core
import numpy as np


def _difference_weights(W,d):
    if W is None:
        return np.eye(d),np.eye(d)
    readout=np.asarray(W,dtype=float)
    if readout.ndim!=2 or readout.shape[1]!=d or not np.isfinite(readout).all():
        raise ValueError("W must be a finite output-by-hidden matrix")
    norms=np.linalg.norm(readout,axis=1)
    active=norms>0
    unit=readout[active]/norms[active,None]
    gram=np.eye(d)
    if len(unit):
        gram+=d*(unit.T@unit)/len(unit)
    return readout,np.linalg.cholesky(gram)


def _difference_frame(data,method,rng):
    """Return synthesis directions as rows. ICA uses a symmetric, odd tanh contrast."""
    d=data.shape[1]
    if len(data)==0:
        return np.eye(d)
    covariance=data.T@data/len(data)
    eigenvalues,vectors=np.linalg.eigh(covariance)
    order=np.argsort(-eigenvalues)
    vectors=vectors[:,order]
    if method=='pca':
        return vectors.T
    if eigenvalues[-1]<=0:
        return np.eye(d)
    scale=np.sqrt(np.maximum(eigenvalues[order],eigenvalues[-1]*1.e-5))
    white=(vectors/scale)@vectors.T
    unwhite=(vectors*scale)@vectors.T
    samples=data@white
    rotation=np.linalg.qr(rng.normal(size=(d,d)))[0]
    for _ in range(100):
        z=np.tanh(samples@rotation.T)
        updated=z.T@samples/len(samples)-(1.-z*z).mean(0)[:,None]*rotation
        u,_,v=np.linalg.svd(updated,full_matrices=False)
        updated=u@v
        converged=np.max(1.-np.abs(np.sum(updated*rotation,axis=1)))<1e-6
        rotation=updated
        if converged:
            break
    return rotation@unwhite


def _difference_lines(points,initial,steps=20):
    """Fit antipodal one-dimensional subspaces to unit displacement directions."""
    axes=initial/np.maximum(np.linalg.norm(initial,axis=1,keepdims=True),1e-30)
    previous=None
    for _ in range(steps):
        assignment=np.argmax(np.abs(points@axes.T),axis=1)
        if previous is not None and np.array_equal(assignment,previous):
            break
        updated=axes.copy()
        for j in range(len(axes)):
            cluster=points[assignment==j]
            if len(cluster):
                _,vectors=np.linalg.eigh(cluster.T@cluster)
                updated[j]=vectors[:,-1]
        axes=updated
        previous=assignment
    return axes


def _difference_params(synthesis,center):
    # Unit-length decoder columns fix the arbitrary scale of a signed coordinate.
    atoms=synthesis/np.maximum(np.linalg.norm(synthesis,axis=1,keepdims=True),1e-30)
    encoder=np.linalg.inv(atoms)
    d=len(atoms)
    model=bipolar_sae_from_basis(encoder,4*d,d)
    center=np.asarray(center,dtype=np.float32)
    model['e']=-model['D']@center
    model['d']=center.copy()
    return model


def paired_feature_values(h,model):
    """Signed coordinates for the matched positive/negative pairs in a difference SAE."""
    encoder=np.asarray(model['D'])
    d=encoder.shape[1]
    return np.asarray(h,dtype=float)@encoder[:d].T+np.asarray(model['e'])[:d]


def _difference_edit(delta,coordinates,axes,metric,k):
    """Greedily copy donor coordinates that remove most joint squared residual energy."""
    residual=delta@metric
    directions=axes@metric
    direction_norm=np.einsum('ij,ij->i',directions,directions)
    selected=np.zeros(coordinates.shape,bool)
    if k==len(axes):
        return coordinates.copy()
    for _ in range(k):
        gain=2.*coordinates*(residual@directions.T)-coordinates**2*direction_norm
        gain[selected]=-np.inf
        ind=gain.argmax(1)
        rows=np.arange(len(ind))
        selected[rows,ind]=True
        residual-=coordinates[rows,ind,None]*directions[ind]
    return np.where(selected,coordinates,0.)


def _difference_pair_stats(delta,coordinates,axes,W,metric,k):
    edited=_difference_edit(delta,coordinates,axes,metric,k)
    error=delta-edited@axes
    target=delta@metric
    joint_error=error@metric
    energy=(target**2).sum(1)
    active=energy>max(1e-30,float(np.max(energy,initial=0.))*1e-20)
    lengths=np.abs(coordinates)*np.linalg.norm(axes@metric,axis=1)
    lengths=lengths[active]
    squared=(lengths**2).sum(1)
    readout_delta=delta@W.T
    readout_error=error@W.T
    def rms_fraction(numer,denom):
        base=float(np.sum(denom**2))
        return float(np.sqrt(np.sum(numer**2)/base)) if base>0 else None
    if len(lengths):
        effective=float(np.mean(lengths.sum(1)**2/np.maximum(squared,1e-30)))
        sorted_square=np.sort(lengths**2,axis=1)[:,::-1]
        concentration=float((sorted_square[:,:k].sum(1)/np.maximum(squared,1e-30)).mean())
        mean_relative=float(np.mean((joint_error[active]**2).sum(1)/energy[active]))
    else:
        effective,concentration,mean_relative=None,None,None
    C=W@axes.T
    loads=np.abs(C)*np.sqrt((coordinates**2).mean(0))
    row_power=(loads**2).sum(1)
    nz=row_power>np.max(row_power,initial=0.)*1.e-24
    fanin=float(np.mean(loads[nz].sum(1)**2/row_power[nz])) if nz.any() else None
    return dict(k=int(k),pairs=len(delta),active_pairs=int(active.sum()),
                joint_nrmse=rms_fraction(joint_error,target),hidden_nrmse=rms_fraction(error,delta),
                readout_nrmse=rms_fraction(readout_error,readout_delta),mean_relative_joint_mse=mean_relative,
                topk_concentration=concentration,effective_changed=effective,readout_effective_fanin=fanin)


def score_difference_sae(model,ha,hb,W=None,k=1):
    """Measure a k-coordinate donor patch against the observed paired change.

    Each patch holds all other coordinates at their source values. Endpoints are
    observed. Intermediate patched states can lie off the data manifold. Edits
    are selected separately per pair with the true target displacement known.
    This scores explanation cost, not prediction of an unseen donor. The score
    uses the signed coordinate as one edit, which can update both ReLU slots.
    Aggregate NRMSE is normalized by the energy of the observed displacement.
    """
    a,b=np.asarray(ha,float),np.asarray(hb,float)
    if a.ndim!=2 or a.shape!=b.shape or not len(a) or not a.shape[1] or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Provide nonempty paired hidden matrices of the same shape")
    d=a.shape[1]
    if isinstance(k,bool) or not isinstance(k,(int,np.integer)) or not 0<=k<=d:
        raise ValueError("k must be an integer from zero through the hidden dimension")
    readout,metric=_difference_weights(W,d)
    z0,z1=paired_feature_values(a,model),paired_feature_values(b,model)
    axes=np.asarray(model['P'],float)[:,:d].T
    result=_difference_pair_stats(b-a,z1-z0,axes,readout,metric,k)
    errors=np.vstack([z0@axes+model['d']-a,z1@axes+model['d']-b])
    endpoints=np.vstack([a,b])
    scale=np.sum((endpoints-endpoints.mean(0))**2)
    result['full_reconstruction_nrmse']=float(np.linalg.norm(errors)/max(np.sqrt(scale),1.e-15))
    return result


def fit_difference_sae(h,ha,hb,W=None,seed=0,method='sparse_changes'):
    """Learn an exactly invertible signed SAE using unlabeled paired hidden states.

    h gives the training activation distribution. ha and hb are corresponding
    measured endpoints. No raw inputs, class labels, task names, or known factors
    enter this routine. W, when present, is any fixed output-by-hidden linear map.
    In sparse_changes mode the loss is mean relative one-edit reconstruction
    error in the joint hidden/readout metric, plus 0.05 times excess normalized
    effective support on an internal pair split. In sparse_changes_compact mode
    select the lowest effective readout fan-in within 0.02 of the best loss.
    Inference uses h alone. Each of d signed coordinates uses two ReLU slots
    in the 4d-slot Top-d representation; the remaining slots are zero padding.
    """
    h,a,b=[np.asarray(x,dtype=float) for x in (h,ha,hb)]
    if h.ndim!=2 or a.ndim!=2 or a.shape!=b.shape or not len(h) or not len(a) or a.shape[1]!=h.shape[1] or not h.shape[1]:
        raise ValueError("Provide a nonempty hidden matrix and two matching endpoint matrices")
    if not all(np.isfinite(x).all() for x in (h,a,b)):
        raise ValueError("The training data must be finite")
    d=h.shape[1];center=h.mean(0);rng=np.random.default_rng(seed)
    readout,metric=_difference_weights(W,d)
    delta=b-a
    lengths=np.linalg.norm(delta,axis=1)
    delta=delta[lengths>max(1.e-15, lengths.max()*1.e-10)]
    if method=='identity':
        return _difference_params(np.eye(d),center)
    if method=='random':
        return _difference_params(np.linalg.qr(rng.normal(size=(d,d)))[0],center)
    if method in ('pca','activation_ica'):
        frame=_difference_frame(h-center,'pca' if method=='pca' else 'ica',rng)
        return _difference_params(frame,center)
    if method=='readout':
        return _difference_params(_difference_frame(readout,'pca',rng),center)
    if method in ('difference_pca','difference_ica'):
        frame=_difference_frame(delta,'pca' if method=='difference_pca' else 'ica',rng)
        return _difference_params(frame,center)
    if method not in ('sparse_changes','sparse_changes_compact'):
        raise ValueError("Unknown difference SAE method")
    if len(delta)<2:
        return _difference_params(np.eye(d),center)
    order=rng.permutation(len(delta))
    n_valid=max(1,len(order)//5)
    train,valid=delta[order[n_valid:]],delta[order[:n_valid]]
    # At most 4,096 training directions are used for angular clustering.
    train=train[:4096]
    valid=valid[:4096]
    frames=[np.eye(d),_difference_frame(train,'pca',rng),_difference_frame(train,'ica',rng),
            _difference_frame(h-center,'pca',rng),_difference_frame(readout,'pca',rng)]
    target=train@metric
    points=target/np.maximum(np.linalg.norm(target,axis=1,keepdims=True),1.e-30)
    initial=[axes@metric for axes in frames[:3]]
    for _ in range(3):
        # Farthest-point seeds draw separate antipodal lines where possible.
        seeds=[points[rng.integers(len(points))]]
        max_cos=np.abs(points@seeds[0])
        while len(seeds)<d:
            weights=np.maximum(0.,1.-np.minimum(1.,max_cos)**2)
            prob=weights/weights.sum() if weights.sum()>1.e-10 else None
            v=points[rng.choice(len(points),p=prob)]
            seeds.append(v)
            max_cos=np.maximum(max_cos,np.abs(points@v))
        initial.append(np.asarray(seeds))
    for frame in initial:
        updated=_difference_lines(points,frame)
        frames.append(np.linalg.solve(metric.T,updated.T).T)
    candidates=[]
    for i,axes in enumerate(frames):
        norms=np.linalg.norm(axes,axis=1,keepdims=True)
        if (norms<1.e-12).any():
            continue
        axes=axes/norms
        if np.linalg.cond(axes)>300.:
            continue
        coords=np.linalg.solve(axes.T,valid.T).T
        scores=_difference_pair_stats(valid,coords,axes,readout,metric,1)
        loss=scores['mean_relative_joint_mse']+.05*(scores['effective_changed']-1.)/max(1,d-1)
        fanin=scores['readout_effective_fanin']
        candidates.append((loss,fanin if fanin is not None else float(d),i,axes))
    best=min(candidates,key=lambda q:(q[0],q[1],q[2]))
    if method=='sparse_changes_compact':
        eligible=[q for q in candidates if q[0]<=best[0]+.02]
        best=min(eligible,key=lambda q:(q[1],q[0],q[2]))
    return _difference_params(best[-1],center)


# %% General feature study / views
def _view_spline(x, knots):
    """Linear interpolation weights for one numerical input, with constant extrapolation."""
    values=np.asarray(x,float)
    if len(knots)==1:
        return np.ones((len(values),1))
    right=np.clip(np.searchsorted(knots,values,side='right'),1,len(knots)-1)
    frac=np.clip((values-knots[right-1])/(knots[right]-knots[right-1]),0,1)
    out=np.zeros((len(values),len(knots)))
    out[np.arange(len(values)),right-1]=1-frac
    out[np.arange(len(values)),right]=frac
    return out


def _view_design(tables,subset):
    a=tables[subset[0]]
    for i in subset[1:]:
        a=(a[:,:,None]*tables[i][:,None,:]).reshape(len(a),-1)
    return a


def _view_component_fit(basis,h,targets,indices,validation,limit):
    """Fit a distinct rectified direction to each real-valued component."""
    from scipy.linalg import null_space
    center=h[indices].mean(0)
    h0=h-center
    vals,u=np.linalg.eigh(h0[indices].T@h0[indices]/len(indices))
    white=(u*(1/np.sqrt(np.maximum(vals,max(1e-8,vals.max()*1e-5)))))@u.T
    X=np.column_stack((h0@white,np.ones(len(h))))
    def corr(a,b):
        a=a-a.mean();b=b-b.mean()
        return float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-10))
    rows=[];bias=[];diagnostics=[]
    for j,t in enumerate(targets):
        if len(rows)>=limit:break
        best=None
        for sign in (1,-1):
            y=sign*t
            axis=np.linalg.lstsq(X[indices],y[indices],rcond=1e-5)[0]
            s=X@axis
            for q in (.10,.40,.70):
                a=axis.copy();a[-1]-=np.quantile(s[indices],q)
                for step in range(5):
                    pred=X@a
                    unit=white@a[:-1];size=np.linalg.norm(unit)
                    if size<1e-8:break
                    unit/=size;offset=a[-1]/size-center@unit
                    trial=np.vstack(rows+[unit])
                    if np.linalg.cond(trial)<35:
                        act=np.maximum(pred,0)
                        quality=.65*corr(act[validation],y[validation])+.35*corr(act[indices],y[indices])
                        if best is None or quality>best[0]:best=(quality,unit.copy(),float(offset),sign)
                    if step==4:break
                    # Alternate fitting an affine output and updating the active input half-space.
                    active=pred[indices]>0
                    if active.sum()<3:break
                    slope,intercept=np.linalg.lstsq(np.column_stack((np.maximum(pred[indices],0),np.ones(len(indices)))),y[indices],rcond=None)[0]
                    if slope<=1e-8:break
                    xi=X[indices][active];yi=(y[indices][active]-intercept)/slope
                    lhs=xi.T@xi+.02*len(xi)*np.eye(xi.shape[1])
                    new=np.linalg.solve(lhs,xi.T@yi+.02*len(xi)*a)
                    a=.5*a+.5*new
        if best is not None:
            quality,unit,offset,sign=best
            rows.append(unit);bias.append(offset);diagnostics.append(dict(component=j,fit_score=quality,orientation=sign))
    if rows:
        a=np.vstack((rows,null_space(np.asarray(rows)).T)); e=np.r_[bias,np.zeros(h.shape[1]-len(rows))]
    else:
        a=np.eye(h.shape[1]);e=np.zeros(h.shape[1])
    return _single_affine_basis(a,e,basis),diagnostics


def fit_local_response_sae(inputs,hidden,responses,*,seed=0,max_group=3,max_components=None,width=None,strategy='residual'):
    """Distill data-estimated small-input response functions into an invertible hidden dictionary.

    Inputs and responses may be real-valued and responses may be vector-valued. An inner
    split selects tensor-product spline groups by held-out reduction in squared response
    error per effective model size. Only fitting rows are supplied to this interface.
    At application time the ordinary signed-pair SAE uses the hidden activation alone.
    Search is combinatorial in the number of observed input coordinates and max_group.
    """
    from itertools import combinations
    x,h,y=[np.asarray(t,float) for t in (inputs,hidden,responses)]
    if y.ndim==1:y=y[:,None]
    if x.ndim!=2 or h.ndim!=2 or y.ndim!=2 or not (len(x)==len(h)==len(y)) or len(h)<24 or min(x.shape[1],h.shape[1],y.shape[1])<1:
        raise ValueError('Provide at least 24 aligned examples of inputs, hidden states and responses.')
    if not all(np.isfinite(t).all() for t in (x,h,y)):raise ValueError('Responses, inputs and hidden states must be finite.')
    width=2*h.shape[1] if width is None else width
    if width<2*h.shape[1] or max_group<1:raise ValueError('Require width >= 2*hidden dimension and max_group >= 1.')
    cap=min(h.shape[1],max_components if max_components is not None else h.shape[1])
    if cap<1:raise ValueError('At least one component must be permitted.')
    tr,va=np.split(np.random.default_rng(seed).permutation(len(x)),[int(.7*len(x))])
    knots=[np.unique(np.quantile(x[tr,j],[0,.5,1])) for j in range(x.shape[1])]
    tab=[_view_spline(x[:,j],k) for j,k in enumerate(knots)]
    res=y-y[tr].mean(0)
    scale=np.std(res[tr],axis=0);res=res/np.where(scale>1e-8,scale,1)
    initial=float(np.mean(res[va]**2))
    if strategy not in ('residual','crossfit'):
        raise ValueError('Choose residual or crossfit.')
    if strategy=='crossfit':
        groups,targets=_view_crossfit_components(tab,res,knots,max_group,cap,seed)
        model,detectors=_view_component_fit(width,h,targets,tr,va,cap)
        return model,dict(groups=groups,detectors=detectors,inner_fit=len(tr),inner_validation=len(va),strategy=strategy)
    bank=[]
    for k in range(1,min(max_group,x.shape[1])+1):
        for g in combinations(range(x.shape[1]),k):
            if any(len(knots[i])==1 for i in g):continue
            X=_view_design(tab,g);X=X-X[tr].mean(0)
            u,v,vt=np.linalg.svd(X[tr],full_matrices=False)
            shrink=v*v/(v*v+.008*len(tr))
            transform=(vt.T*(v/(v*v+.008*len(tr))))@u.T
            bank.append((g,X,transform,max(shrink.sum(),1.)))
    used=[];targets=[];chosen=[]
    for _ in range(cap):
        best=None
        for g,X,T,df in bank:
            if g in used:continue
            coeff=T@res[tr]
            # Each component is scalar. Estimate its output direction only on fitting examples.
            _,_,vt=np.linalg.svd(X[tr]@coeff,full_matrices=False);v=vt[0]
            z=(X@coeff)@v
            change=(2*np.sum((res[va]@v)*z[va])-z[va]@z[va])/(len(va)*res.shape[1])
            score=change/(df**.65)
            if best is None or score>best[0]:best=(score,change,g,z,v)
        if best is None or best[1]<.015*max(initial,1e-12):break
        score,gain,g,z,v=best
        used.append(g);targets.append(z);chosen.append(dict(inputs=list(g),validation_gain=float(gain),score=float(score)))
        res=res-z[:,None]*v
    model,detectors=_view_component_fit(width,h,targets,tr,va,cap)
    return model,dict(groups=chosen,detectors=detectors,inner_fit=len(tr),inner_validation=len(va))

def _view_crossfit_components(tables,y,knots,max_group,cap,seed):
    """Rank local response surfaces by out-of-fold predictive gain beyond previously selected ones."""
    from itertools import combinations
    n=len(y);indices=np.random.default_rng(seed+601).permutation(n)
    folds=np.array_split(indices,4)
    bank=[]
    for arity in range(1,min(max_group,len(tables))+1):
        for group in combinations(range(len(tables)),arity):
            if any(len(knots[i])==1 for i in group):continue
            X=_view_design(tables,group)
            preds=np.zeros_like(y)
            for hold in folds:
                keep=np.ones(n,bool);keep[hold]=False
                Xk=X[keep];lam=.012*len(Xk)
                beta=np.linalg.solve(Xk.T@Xk+lam*np.eye(X.shape[1]),Xk.T@y[keep])
                preds[hold]=X[hold]@beta
            beta=np.linalg.solve(X.T@X+.012*n*np.eye(X.shape[1]),X.T@y)
            full=X@beta;full-=full.mean(0);preds-=preds.mean(0)
            v=np.linalg.svd(full,full_matrices=False)[2][0]
            bank.append((group,preds@v,full@v,max(1,X.shape[1]-1)))
    y=y-y.mean(0);base=max(np.sum(y*y),1e-14);r=y.copy()
    chosen=[];targets=[];used=[];orth=np.empty((n,0))
    for j in range(cap):
        best=None
        for k,(group,oof,full,df) in enumerate(bank):
            if k in used:continue
            g=oof-orth@(orth.T@oof)
            power=g@g
            if power<1e-10:continue
            gains=g@r
            gain=(gains@gains)/(power*base)
            score=gain/(df**.32)
            if best is None or score>best[0]:best=(score,gain,k,g/np.sqrt(power))
        if best is None or best[1]<.035:break
        score,gain,k,q=best;used.append(k)
        group,oof,full,df=bank[k]
        orth=np.column_stack((orth,q));r=y-orth@(orth.T@y)
        chosen.append(dict(inputs=list(group),validation_gain=float(gain),score=float(score)))
        targets.append(full)
    return chosen,targets


# %% General feature study / projection
def _general_sparse_ridge_fit(x,y,hold,targets,width,binary,seed,steps=220):
    """Fit a smooth single-hidden-layer regression/classification model by full-batch Adam."""
    import numpy as np
    from scipy.special import expit
    rng=np.random.default_rng(seed)
    n,p=x.shape;q=y.shape[1]
    a=rng.normal(size=(p,width))/np.sqrt(p)
    b=rng.uniform(-.4,.4,size=width)
    c=rng.normal(size=(width,q))/np.sqrt(width)
    base=np.mean(y,axis=0)
    offset=np.log((base+.02)/(1.-base+.02)) if binary else base.copy()
    parameters=[a,b,c,offset]
    first=[np.zeros_like(v) for v in parameters]
    second=[np.zeros_like(v) for v in parameters]
    best=None
    penalty=.0018 if binary else .001
    for it in range(1,steps+1):
        raw=x@a+b
        z=np.logaddexp(0.,5.*raw)/5.
        prediction=z@c+offset
        diff=(expit(prediction)-y if binary else prediction-y)/(n*q)
        graw=(diff@c.T)*expit(5.*raw)
        # Smooth path-L1 penalizes irrelevant input coordinates and unused outgoing units.
        anorm=np.sqrt(a*a+1e-6)
        cnorm=np.sqrt(np.sum(c*c,axis=1)+1e-6)
        grads=[x.T@graw+penalty*(a/anorm)*cnorm,
               graw.sum(0),
               z.T@diff+penalty*(c/cnorm[:,None])*anorm.sum(0)[:,None],
               diff.sum(0)]
        for j,(value,grad) in enumerate(zip(parameters,grads)):
            first[j]*=.9;first[j]+=.1*grad
            second[j]*=.999;second[j]+=.001*grad**2
            value-=.045*(first[j]/(1.-.9**it))/(np.sqrt(second[j]/(1.-.999**it))+1.e-8)
        if it in (80,150,steps):
            zz=np.logaddexp(0.,5.*(hold@a+b))/5.
            s=zz@c+offset
            loss=float(np.mean(np.logaddexp(0.,s)-targets*s)) if binary else float(np.mean((s-targets)**2))
            if best is None or loss<best[0]:
                best=loss,[v.copy() for v in parameters]
    return best


def fit_projection_response_sae(inputs,hidden,responses,*,seed=0,width=None):
    """Fit sparse ridge functions to observed responses, then distill their activations into an SAE.

    Input axes may be arbitrary real measurements. Ridge directions and output weights
    have unrestricted signs. The output link is logistic for observed binary outputs
    and linear for other responses. Neither a feature grammar nor generating factors
    are supplied. A training-only inner validation split selects network width, random
    start and optimizer checkpoint. Returned SAE parameters depend only on h at inference.
    """
    import numpy as np
    x,h,y=[np.asarray(v,float) for v in (inputs,hidden,responses)]
    if y.ndim==1:y=y[:,None]
    if x.ndim!=2 or h.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or len(h)!=len(x) or len(x)<24 or min(x.shape[1],y.shape[1],h.shape[1])<1 or not all(np.isfinite(v).all() for v in (x,h,y)):
        raise ValueError('Provide at least 24 aligned, finite observations of inputs, hidden states and responses.')
    d=h.shape[1];width=4*d if width is None else width
    if width<2*d:raise ValueError('Signed-pair SAE needs at least twice the hidden dimension.')
    tr,va=np.split(np.random.default_rng(seed).permutation(len(x)),[int(.75*len(x))])
    xx=(x-x[tr].mean(0))/np.maximum(x[tr].std(0),1.e-8)
    binary=bool(np.isin(y[tr],[0.,1.]).all())
    yy=y if binary else (y-y[tr].mean(0))/np.maximum(y[tr].std(0),1.e-8)
    avg=yy[tr].mean(0)
    if binary:
        pr=np.clip(avg,.01,.99)
        base_loss=float(np.mean(-yy[va]*np.log(pr)-(1.-yy[va])*np.log(1.-pr)))
    else:
        base_loss=float(np.mean((yy[va]-avg)**2))
    choices=sorted(set(min(d,k) for k in (1,2,3,4,6,8)))
    best=None
    for m in choices:
        for start in range(2):
            loss,params=_general_sparse_ridge_fit(xx[tr],yy[tr],xx[va],yy[va],m,binary,seed+1811*m+43*start)
            key=loss+.008*m*max(.1,base_loss)
            if best is None or key<best[0]:best=(key,loss,m,params)
    _,loss,m,(a,b,c,offset)=best
    z=np.logaddexp(0.,5.*(xx@a+b))/5.
    effects=z[tr].std(0)*np.linalg.norm(c,axis=1)
    ids=np.argsort(-effects)
    ids=[int(j) for j in ids if effects[j]>.02*max(1.e-8,effects.max())] if loss<.98*base_loss else []
    model,detectors=_view_component_fit(width,h,[z[:,j] for j in ids],tr,va,d)
    groups=[dict(inputs=np.flatnonzero(np.abs(a[:,j])>.1*np.max(np.abs(a[:,j]))).tolist(),
                 response_effect=float(effects[j])) for j in ids]
    return model,dict(groups=groups,detectors=detectors,inner_fit=len(tr),inner_validation=len(va),
             raw_hidden_width=int(m),inner_loss=loss,constant_loss=base_loss,binary_link=binary,
             ridge_columns=ids,input_center=x[tr].mean(0).tolist(),input_scale=np.maximum(x[tr].std(0),1.e-8).tolist(),
             encoder_weights=a.tolist(),encoder_bias=b.tolist(),output_weights=c.tolist(),
             output_bias=offset.tolist(),response_center=(np.zeros_like(avg) if binary else y[tr].mean(0)).tolist(),
             response_scale=(np.ones_like(avg) if binary else np.maximum(y[tr].std(0),1.e-8)).tolist())


def _general_projection_pilot_job(task):
    family,case=task
    if family=='smooth':
        return _general_view_case(case,projection_only=True)
    c=make_single_sae_case('development',family,case)
    tr,va,te=c['fit'],c['val'],c['test']
    x,h,y=c['bits'],c['h'],c['out']
    d=h.shape[1]
    p,meta=fit_projection_response_sae(x[tr],h[tr],y[tr],seed=c['seed'],width=4*d)
    z=matched_sae_codes(h,p,d)
    named=len(meta['detectors'])
    xx=(x-np.asarray(meta['input_center']))/np.asarray(meta['input_scale'])
    zz=np.logaddexp(0.,5*(xx@meta['encoder_weights']+meta['encoder_bias']))/5
    pr=(zz@meta['output_weights']+meta['output_bias']).ravel()>0
    return dict(family=family,case=case,seed=c['seed'],n_named=named,
        raw_teacher_agreement=float(np.mean(pr[te]==y[te])),
        named_r=_general_view_match(z[:,:named],c['truth'],tr,te),
        all_signed_pair_relu_r=_general_view_match(z,c['truth'],tr,te),
        raw_training_metadata=meta)


def run_general_projection_pilot(workers=1,smooth_seeds=(257977,282491,293831,302123,319543,331447)):
    """Old development teachers and the same smooth-component seeds only."""
    boolean=[(family,case) for family in ('DNF','CNF') for case in range(6)]
    smooth=[('smooth',s) for s in smooth_seeds]
    records=_single_sae_jobs(_general_projection_pilot_job,boolean+smooth,workers)
    return dict(development=records[:len(boolean)],smooth=records[len(boolean):])


# %% General feature study / regions
def _regional_outputs(values,kind):
    y=np.asarray(values)
    if kind not in ('auto','numeric','categorical'):
        raise ValueError('response_kind must be auto, numeric, or categorical')
    if y.ndim==1 or (y.ndim==2 and y.shape[1]==1):
        scalar=y.ravel()
        _,labels=np.unique(scalar,return_inverse=True)
        categorical=kind=='categorical' or (kind=='auto' and labels.max()+1<=min(12,len(y)//8))
        if categorical:
            y=np.eye(int(labels.max())+1)[labels]
        else:
            y=scalar[:,None]
    elif kind=='categorical':
        raise ValueError('Provide one category per row, or provide multivariate numeric responses')
    y=np.asarray(y,dtype=float)
    if y.ndim!=2 or not y.shape[1] or not np.isfinite(y).all():
        raise ValueError('Provide finite numeric responses or scalar category labels')
    centered=y-y.mean(0);scales=centered.std(0)
    return centered/np.where(scales>1.e-8,scales,1.)


def _regional_scores(membership,response,training,arity):
    """Estimate local flatness, shift from the global mean, and effective support on fitting data."""
    m=membership[training];y=response[training];g=y.mean(0);spread=np.mean(np.var(y,axis=0))
    if spread<1.e-14:return np.zeros(m.shape[1])
    mass=m.mean(0);total=m.sum(0);den=np.maximum(total,1.e-12)
    mean=m.T@y/den[:,None]
    residual=np.maximum(0.,m.T@np.mean(y*y,axis=1)/den-np.mean(mean*mean,axis=1))
    shift=np.sqrt(np.mean((mean-g)**2,axis=1)/spread)
    flat=1./(1.+2.5*residual/spread)
    reliability=total/(total+3.)
    result=(mass**.48)*flat**2*np.minimum(1.,2.*shift)*reliability/(1.+.05*(arity-1))
    return np.where((total>=2.5)&(mass<.90),result,0.)


def fit_regional_response_sae(x,h,y,*,seed=0,width=None,anchors=40,beam=3,max_axes=5,response_kind='auto'):
    """Distill localized regions of stable numerical response into paired ReLU features.

    Propose neighborhoods around observed numeric samples, grow their relevant dimensions
    by beam search, and rank them by soft support, response variance, and response shift.
    No discrete input model, output orientation, latent annotations, or intervention labels
    enter fitting. Named input coordinates define locality; rotated inputs define a different task.
    """
    x,h=np.asarray(x,float),np.asarray(h,float)
    if x.ndim!=2 or h.ndim!=2 or len(x)!=len(h) or len(y)!=len(x) or min(x.shape[1],h.shape[1])<1 or len(x)<24:
        raise ValueError('Provide at least 24 aligned raw inputs, hidden activations, and numerical responses')
    if not np.isfinite(x).all() or not np.isfinite(h).all() or min(anchors,beam,max_axes)<1:
        raise ValueError('Use finite inputs and positive search budgets')
    width=4*h.shape[1] if width is None else width
    if width<2*h.shape[1]:raise ValueError('The signed frame needs at least twice the hidden dimension')
    y=_regional_outputs(y,response_kind)
    rng=np.random.default_rng(seed)
    tr,va=np.split(rng.permutation(len(x)),[int(.72*len(x))])
    # A single scale per raw coordinate is fitted on inner training sites.
    scale=x[tr].std(0);scale=np.where(scale>1.e-9,scale,1.)
    all_rows=np.arange(len(x))
    bank={}
    for anchor in rng.choice(tr,min(anchors,len(tr)),replace=False):
        kernel=np.exp(-.5*((x-x[anchor])/(.65*scale))**2)
        previous={():np.ones(len(x))}
        for depth in range(1,min(max_axes,x.shape[1])+1):
            extensions={}
            for group,weight in previous.items():
                for col in range(x.shape[1]):
                    if col in group:continue
                    ids=tuple(sorted((*group,col)))
                    if ids not in extensions:extensions[ids]=weight*kernel[:,col]
            if not extensions:break
            names=list(extensions);mat=np.column_stack(list(extensions.values()))
            inner=_regional_scores(mat,y,tr,depth)
            hold=_regional_scores(mat,y,va,depth)
            pooled=_regional_scores(mat,y,all_rows,depth)
            score=.78*pooled+.22*np.minimum(inner,hold)
            chosen=np.argsort(-inner,kind='stable')[:beam]
            previous={}
            for j in chosen:
                if inner[j]<=0:break
                group=names[j];weight=mat[:,j];previous[group]=weight
                key=(group,tuple(x[anchor,list(group)].tolist()))
                if key not in bank or score[j]>bank[key][0]:
                    bank[key]=(float(score[j]),weight,group,int(anchor))
    regions=list(bank.values())
    targets=[];info=[]
    if regions:
        order=np.argsort([-r[0] for r in regions])[:350]
        regions=[regions[i] for i in order]
        weights=np.asarray([r[1] for r in regions])
        strengths=np.array([r[0] for r in regions])
        diversity=np.ones(len(weights));initial=float(strengths.max())
        for _ in range(h.shape[1]):
            choice=strengths*diversity
            pick=int(np.argmax(choice))
            if initial<=0 or choice[pick]<.22*initial:break
            raw,selected,group,anchor=regions[pick]
            info.append(dict(inputs=list(group),center=x[anchor,list(group)].tolist(),bandwidth=(.65*scale[list(group)]).tolist(),
                             support=float(selected.mean()),fit_score=raw,diversity_score=float(choice[pick])))
            targets.append(selected)
            intersection=np.minimum(weights,selected).sum(1)
            shared=intersection/np.maximum(np.maximum(weights,selected).sum(1),1.e-12)
            diversity=np.minimum(diversity,(1.-shared)**1.45)
            strengths[pick]=0.
    model,detectors=_view_component_fit(width,h,targets,tr,va,h.shape[1])
    return model,dict(regions=info,detectors=detectors,proposal_count=len(bank),
                      assumptions='Numeric input neighborhoods with coordinate-wise bandwidth and locally stable responses')


def _regional_alignment(activations,factors,calibration,test):
    from scipy.optimize import linear_sum_assignment
    def norms(arr):
        centered=arr-arr.mean(0)
        return centered/np.maximum(1.e-12,np.linalg.norm(centered,axis=0))
    if not activations.shape[1]:return 0.
    assign=norms(activations[calibration]).T@norms(factors[calibration])
    row,col=linear_sum_assignment(-np.abs(assign))
    corr=norms(activations[test]).T@norms(factors[test])
    return float(np.sum(np.sign(assign[row,col])*corr[row,col])/factors.shape[1])


def _regional_continuous_case(seed):
    """Smooth continuous responses in three localized regimes with known graded magnitudes."""
    from scipy.special import expit
    rng=np.random.default_rng(seed)
    n,d=860,8
    x=rng.uniform(-1.,1.,size=(n,6))
    raw_order=rng.permutation(6);centers=rng.uniform(-.30,.30,size=(3,2))
    factors=[]
    for j in range(3):
        displacement=x[:,raw_order[2*j:2*j+2]]-centers[j]
        radius2=np.sum(displacement**2,axis=1)
        factors.append(expit(13.*(.27-radius2)))
    factors=np.column_stack(factors)
    nuisances=np.column_stack([x[:,:3],np.sin(2.3*x[:,4]),x[:,2]*x[:,5]])
    axes=np.linalg.qr(rng.normal(size=(d,d)))[0]
    hidden=np.column_stack((factors,nuisances))@axes+rng.normal(0.,.008,size=(n,d))
    coeff=np.asarray([1.3,-.9,.75])
    response=factors@coeff+.15*np.sin(2.*x[:,4])+rng.normal(0,.045,size=n)
    fit,val,test=np.split(rng.permutation(n),[440,600])
    models={'identity':(bipolar_sae_from_basis(np.eye(d),4*d,d),{})}
    for name in ('regional','shuffled_response'):
        target=response[fit].copy()
        if name=='shuffled_response':target=rng.permutation(target)
        models[name]=fit_regional_response_sae(x[fit],hidden[fit],target,seed=seed+1,width=4*d)
    scores={}
    for name,(model,info) in models.items():
        z=matched_sae_codes(hidden,model,d);restored=z@model['P'].T+model['d']
        item=dict(full_alignment=_regional_alignment(z,factors,val,test),
                  reconstruction_nrmse=float(np.linalg.norm(restored[test]-hidden[test])/np.linalg.norm(hidden[test]-hidden[fit].mean(0))))
        if info:
            raw=np.column_stack([np.exp(-.5*np.sum(((x[:,v['inputs']]-np.asarray(v['center']))/np.asarray(v['bandwidth']))**2,axis=1))
                           for v in info['regions']]) if info['regions'] else np.empty((n,0))
            item.update(input_region_alignment=_regional_alignment(raw,factors,val,test),
                        named_alignment=_regional_alignment(z[:,:len(info['detectors'])],factors,val,test),
                        n_regions=len(info['regions']),n_detectors=len(info['detectors']),selection=info)
        scores[name]=item
    return dict(seed=int(seed),train_sites=len(fit),calibration_sites=len(val),test_sites=len(test),
                centers=centers.tolist(),raw_permutation=raw_order.tolist(),scores=scores)


def run_regional_response_controls(seeds=(366127,366149,366163,366173,366193,366217)):
    """A graded response benchmark with independently sampled continuous input sites."""
    return dict(protocol='Six continuous-input smooth-regime regression problems. Three graded radial factors drive a noisy real-valued scalar response and are mixed with continuous nuisance variables into the eight-dimensional hidden state. The learner sees the raw inputs, hidden state and scalar responses on 440 training sites only. Align learned features with the known continuous factors on 160 separate calibration sites; score signed correlation on 260 fresh test sites. Regime definitions and factor values enter only the generator and evaluation.',
                cases=[_regional_continuous_case(seed) for seed in seeds])


# %% General feature study / rate
# %% Price the native matrix after a donor feature is patched
def score_edit_rate_sae(model,packet,ha,hb,W,bias=None,decision=None,k=1):
    """Replay a donor using <=k signed-coordinate copies in the actual finite C packet.

    For k=1 enumerate every coordinate and the no-edit action exactly. For k>1
    use greedy matching pursuit without reusing coordinates. The hidden and
    normalized frozen-row displacement errors have equal total weight for
    isotropic hidden noise. Each signed edit updates both ReLU slots.
    """
    import numpy as np
    a,b,W=np.asarray(ha,float),np.asarray(hb,float),np.asarray(W,float)
    if a.ndim!=2 or b.shape!=a.shape or not len(a) or W.ndim!=2 or not len(W) or W.shape[1]!=a.shape[1]:
        raise ValueError('Supply same-shape endpoint matrices and a nonempty output-by-hidden W.')
    n,d=a.shape
    if isinstance(k,bool) or not isinstance(k,(int,np.integer)) or not 0<=k<=d:
        raise ValueError('k must be an integer from zero through the hidden dimension.')
    bias=np.zeros(len(W)) if bias is None else np.asarray(bias,float)
    if bias.shape!=(len(W),) or not all(np.isfinite(x).all() for x in (a,b,W,bias)):
        raise ValueError('Use finite endpoints, weights and bias aligned to W.')
    ca,cb=paired_feature_values(a,model),paired_feature_values(b,model)
    diff=cb-ca
    delta_h=b-a
    target=delta_h@W.T
    C=np.asarray(packet['coef'],float)
    axes=np.asarray(model['P'],float)[:,:d].T
    positive=np.maximum(cb,0)-np.maximum(ca,0)
    negative=np.maximum(-cb,0)-np.maximum(-ca,0)
    # Each donor change goes through the actual two transmitted columns of C.
    native_parts=positive[:,:,None]*C[:,:d].T+negative[:,:,None]*C[:,d:2*d].T
    norm=np.linalg.norm(W,axis=1)
    active=norm>0
    scale=np.zeros_like(norm)
    if active.any():
        scale[active]=np.sqrt(d/active.sum())/norm[active]
    hidden_parts=diff[:,:,None]*axes
    parts=np.concatenate((hidden_parts,native_parts*scale),axis=2)
    joint_target=np.column_stack((delta_h,target*scale))
    residual=joint_target.copy()
    selected=np.zeros((n,d),bool)
    rows=np.arange(n)
    sizes=np.einsum('nij,nij->ni',parts,parts)
    for _ in range(k):
        gains=2*np.einsum('nj,nij->ni',residual,parts)-sizes
        gains[selected]=-np.inf
        j=np.argmax(gains,axis=1)
        use=gains[rows,j]>0
        if not use.any():
            break
        selected[rows[use],j[use]]=True
        residual[use]-=parts[rows[use],j[use]]
    hidden_error=delta_h-np.einsum('ni,nij->nj',selected,hidden_parts)
    native_patch=np.einsum('ni,nij->nj',selected,native_parts)
    y0=a@W.T+bias
    y1=b@W.T+bias
    def readout(z):
        return (np.maximum(z,0)@C[:,:d].T+np.maximum(-z,0)@C[:,d:2*d].T+packet['bias'])
    base,donor=readout(ca),readout(cb)
    def ratio(v,t):
        total=np.linalg.norm(t)
        return float(np.linalg.norm(v)/total) if total>1.e-15 else None
    def different(x,y):
        if decision is None:
            return None
        left,right=np.asarray(decision(x)),np.asarray(decision(y))
        if left.shape!=right.shape or left.ndim==0 or len(left)!=len(x):
            raise ValueError('decision must return one label or label vector per input.')
        return int(np.any((left!=right).reshape(len(left),-1),axis=1).sum())
    inter=different(base+native_patch,y1)
    ordinary=different(np.vstack((base,donor)),np.vstack((y0,y1)))
    return dict(k=int(k),pairs=n,joint_nrmse=ratio(residual,joint_target),
                hidden_nrmse=ratio(hidden_error,delta_h),readout_nrmse=ratio(native_patch-target,target),
                mean_edited=float(selected.sum(1).mean()),patched_decision_disagreements=inter,
                ordinary_endpoint_disagreements=ordinary,
                mean_abs_patched_output_error=float(np.mean(np.abs(base+native_patch-y1))))


def _edit_rate_fit_all(h,ha,hb,hcal,hacal,hbcal,W,bias,decision,seed,slack,epsilon):
    import numpy as np
    h,ha,hb,hcal,hacal,hbcal,W=[np.asarray(x,float) for x in (h,ha,hb,hcal,hacal,hbcal,W)]
    if h.ndim!=2 or not h.shape[1] or hcal.ndim!=2 or hcal.shape[1]!=h.shape[1] or min(len(h),len(hcal))<2:
        raise ValueError('Provide at least two ordinary fitting and calibration states of the same width.')
    d=h.shape[1]
    if W.ndim!=2 or not len(W) or W.shape[1]!=d:
        raise ValueError('W must have one row per native preactivation and one column per hidden input.')
    bias=np.zeros(len(W)) if bias is None else np.asarray(bias,float)
    if bias.shape!=(len(W),) or not all(np.isfinite(x).all() for x in (h,ha,hb,hcal,hacal,hbcal,W,bias)):
        raise ValueError('Training and calibration inputs and the frozen affine map must be finite.')
    if not np.isfinite(slack) or slack<0 or not np.isfinite(epsilon) or epsilon<=0:
        raise ValueError('Require a nonnegative finite edit slack and positive finite row tolerance.')
    for a,b in ((ha,hb),(hacal,hbcal)):
        if a.ndim!=2 or a.shape!=b.shape or a.shape[1]!=d or not len(a):
            raise ValueError('Use at least one aligned pair on both fitting and calibration splits.')
    scales=(h@W.T+bias).std(0)
    scales=np.where(scales>1.e-12,scales,1.)
    rec_scale=max(float(np.sqrt(h.var(0).mean())),1.e-12)
    checks=(h,hcal,np.vstack((ha,hb)),np.vstack((hacal,hbcal)))
    tables={};models={}
    budget=.8*epsilon
    for name in ('original','identity','pca','difference_ica','sparse_changes','sparse_changes_compact','readout'):
        model=(bipolar_sae_from_basis(np.eye(d),4*d,d) if name=='original' else
               fit_difference_sae(h,ha,hb,W=W,seed=seed,method=name))
        model,packet,_=train_native_rate_sae(h,hcal,W,bias,start=model,topk=d,decision=decision,
                                            epsilon=epsilon,rounds=0)
        def verify(message):
            return [_matrix_eval(x,model,W,bias,d,scales,rec_scale,decision,[message],budget)[0] for x in checks]
        audits=verify(packet)
        fallback=False
        if not all(r['passed'] for r in audits):
            # The native trainer fits the packet on ordinary samples. If it fails
            # there or on paired endpoints, try the full native float32 matrix.
            packet=_native_basis_packet(W@model['P'],W@model['d']+bias,b'',0)
            audits=verify(packet)
            fallback=True
        pair=score_edit_rate_sae(model,packet,hacal,hbcal,W,bias,decision,1)
        # If every validation pair is identical, fidelity does not distinguish
        # bases and all feasible candidates have equal edit cost by convention.
        edit=pair['joint_nrmse'] if pair['joint_nrmse'] is not None else 0.
        tables[name]=dict(bits=int(packet['bits']),joint_nrmse=float(edit),
                          feasible=all(r['passed'] for r in audits),full_packet_fallback=fallback,
                          row_worst=max(a['worst'] for a in audits),
                          disagreements=sum(a['disagreements'] for a in audits),calibration_patch=pair)
        models[name]=(model,packet)
    feasible=[name for name in tables if tables[name]['feasible']]
    if not feasible:
        raise ValueError('No finite candidate preserves the fitting/calibration decisions and requested row tolerance.')
    best_edit=min(tables[name]['joint_nrmse'] for name in feasible)
    eligible=[name for name in feasible if tables[name]['joint_nrmse']<=best_edit+slack+1.e-12]
    chosen=min(eligible,key=lambda name:(tables[name]['bits'],tables[name]['joint_nrmse']))
    diagnostics=dict(selected_method=chosen,candidates=tables,eligible=eligible,
                     best_edit=best_edit,slack=float(slack),epsilon=float(epsilon),calibration_margin=budget,
                     train_row_scales=scales.tolist(),reconstruction_scale=rec_scale)
    return models[chosen][0],models[chosen][1],diagnostics,models


def fit_edit_rate_sae(h,ha,hb,hcal,hacal,hbcal,W,bias=None,decision=None,seed=0,slack=.02,epsilon=.25):
    """Choose the fewest actual C packet bits within slack of the best donor-patch NRMSE.

    Fits dictionaries on ordinary training states h and observed training pairs ha,hb.
    Validation uses hcal and its independent pair set hacal,hbcal. All candidates
    must preserve any supplied decisions exactly and every W row to .8*epsilon
    relative RMS on both ordinary splits and both sets of paired endpoints. If the
    compressed proposal fails, a full float32 native packet is tried for that basis.
    If every basis fails, raise ValueError. On unseen states both guards need an
    independent audit. The reported bit cost is conditional on the dictionary.
    """
    m,p,info,_=_edit_rate_fit_all(h,ha,hb,hcal,hacal,hbcal,W,bias,decision,seed,slack,epsilon)
    return m,p,info


def _edit_rate_audit(models,diagnostics,htest,ta,tb,W,bias,decision):
    results={}
    for name,(model,packet) in models.items():
        d=htest.shape[1]
        scales=np.asarray(diagnostics['train_row_scales'])
        native=_matrix_eval(htest,model,W,bias,d,scales,diagnostics['reconstruction_scale'],decision,
                            [packet],diagnostics['epsilon'])[0]
        pair=score_edit_rate_sae(model,packet,ta,tb,W,bias,decision,1)
        results[name]=dict(bits=packet['bits'],ordinary=native,patch=pair)
    return results


def run_difference_rate_study(seeds=range(63379,63385)):
    """Fresh hidden continuous mixtures with sparse and dense downstream W, each frozen before training."""
    from threadpoolctl import threadpool_limits
    cases=[]
    with threadpool_limits(1):
        for seed in seeds:
            rng=np.random.default_rng(seed)
            d=6
            q1,r1=np.linalg.qr(rng.normal(size=(d,d)));q2,r2=np.linalg.qr(rng.normal(size=(d,d)))
            mixture=(q1*np.sign(np.diag(r1)))@np.diag(np.linspace(.7,1.4,d))@(q2*np.sign(np.diag(r2)))
            ordinary=rng.normal(size=(2100,d))
            z,hcal0,hte0=np.split(ordinary,[1000,1400])
            source=rng.normal(size=(2050,d))
            target=source.copy()
            target[np.arange(len(source)),rng.integers(d,size=len(source))]=rng.normal(size=len(source))
            fit_a,ca,ta=np.split(source@mixture,[1000,1450])
            fit_b,cb,tb=np.split(target@mixture,[1000,1450])
            h,hcal,htest=z@mixture,hcal0@mixture,hte0@mixture
            rows=rng.normal(size=(8,d))
            sparse=np.zeros((8,d))
            for x in sparse:
                ids=rng.choice(d,2,replace=False)
                x[ids]=rng.choice([-1,1],2)*rng.uniform(.6,1.4,2)
            for name,bank in (('two_factor_W',sparse),('dense_W',rows)):
                W=np.linalg.solve(mixture,bank.T).T
                bias=rng.normal(size=len(W))
                selected,p,diag,models=_edit_rate_fit_all(h,fit_a,fit_b,hcal,ca,cb,W,bias,None,seed,.02,.25)
                test=_edit_rate_audit(models,diag,htest,ta,tb,W,bias,None)
                corr=_difference_factor_alignment(paired_feature_values(hcal,selected),hcal0,paired_feature_values(htest,selected),hte0)
                cases.append(dict(seed=int(seed),family=name,selection=diag,test=test,
                    selected_factor_correlation=corr,selected_heads=[x.hex() for x in p['heads']]))
    return dict(protocol='Six independent well-conditioned Gaussian mixtures with single-factor replacements, 1000 fitting, 450 calibration and 600 test contrasts. Six coordinates, eight frozen downstream rows, either each using two factors or dense. Absolute one-edit slack .02, per-row tolerance .25, fitting/calibration margin .20. Rate in actual 4d-slot binary32 native packets, conditional on dictionary. Factor labels used only in the final match.',cases=cases)


def run_difference_rate_digits_study(seeds=(321579,321683)):
    """Native finite C selector on fresh learned digit classifiers, including unchanged-class guards."""
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits
    import warnings
    dataset=load_digits()
    images=np.asarray(dataset.images,float)/16.
    labels=np.asarray(dataset.target)
    rows=[]
    with threadpool_limits(1),warnings.catch_warnings():
        warnings.simplefilter('ignore',category=ConvergenceWarning)
        for seed in seeds:
            tr,rest=train_test_split(np.arange(len(images)),train_size=.6,stratify=labels,random_state=seed)
            va,te=train_test_split(rest,test_size=.5,stratify=labels[rest],random_state=seed+1)
            teacher=MLPClassifier(hidden_layer_sizes=(12,),activation='tanh',solver='adam',max_iter=210,
                  alpha=.001,batch_size=96,random_state=seed+2).fit(images[tr].reshape(len(tr),-1),labels[tr])
            def hidden(x):
                return np.tanh(x.reshape(len(x),-1)@teacher.coefs_[0]+teacher.intercepts_[0])
            def pairs(indices,offset):
                a,b,_=_paired_digit_views(images[indices],np.random.default_rng(seed+offset))
                return hidden(a),hidden(b)
            h,cal,test=[hidden(images[i]) for i in (tr,va,te)]
            a,b=pairs(tr,3);ca,cb=pairs(va,4);ta,tb=pairs(te,5)
            W=teacher.coefs_[-1].T;bias=teacher.intercepts_[-1]
            def classify(values):
                return np.argmax(values,axis=1)
            _,packet,diag,models=_edit_rate_fit_all(h,a,b,cal,ca,cb,W,bias,classify,seed,.02,.25)
            out=_edit_rate_audit(models,diag,test,ta,tb,W,bias,classify)
            rows.append(dict(seed=int(seed),fit=len(tr),validation=len(va),test_count=len(te),
                             selection=diag,test=out,selected_heads=[x.hex() for x in packet['heads']],
                             teacher_accuracy=float(np.mean(classify(test@W.T+bias)==labels[te]))))
    return dict(protocol='Two fresh 60/20/20 stratified digit splits, 12-unit tanh network per split. The selector sees unlabeled relative hidden changes pooled across horizontal shifts, vertical shifts and stroke changes. Held-out edits involve new input images from the same transformation distribution. Every finite candidate must preserve every unmodified fitting/calibration prediction on ordinary samples and both endpoints as well as the .20 row margin. Test .25; no test selection.',cases=rows)


# %% General feature study / response_rate
def fit_response_rate_sae(inputs,hidden,responses,hcal,W,bias=None,decision=None,method='projection',
                          width=None,seed=0,epsilon=.25):
    """Fit SAE detectors from a numerical response and minimize finite readout size conditional on them.

    inputs, hidden and responses contain aligned training samples only. hcal contains
    independent calibration activations for coding C. Projection uses sparse ridge
    functions; regions uses local neighborhoods; local uses small-input response
    surfaces. An optional decision function consumes native affine outputs, e.g. for
    categorical fidelity. At inference neither inputs nor responses nor pairs are needed.
    Fit-and-calibration feasibility is recorded in meta['completion']['calibration'].
    """
    h=np.asarray(hidden,dtype=float)
    if h.ndim!=2 or not h.shape[1]:
        raise ValueError('Use a matrix of training hidden states.')
    models={'projection':fit_projection_response_sae,'regions':fit_regional_response_sae,'local':fit_local_response_sae}
    if method not in models:
        raise ValueError('Select projection, regions or local as the response model.')
    d=h.shape[1];width=4*d if width is None else width
    p,info=models[method](inputs,h,responses,seed=seed,width=width)
    named=list(range(len(info['detectors'])))
    model,packet,completion=complete_fixed_feature_readout(
        p,named,h,hcal,W,bias=bias,decision=decision,seed=seed,epsilon=epsilon)
    meta=dict(info,method=method,topk=d,completion=completion,named_ids=completion['named'],
              conditional_C_bits=int(packet['bits']),affine_dictionary_bits=2+32*(d*d+d))
    return model,packet,meta


def run_response_rate_controls(seeds=(413761,413779,413783)):
    """Test exact detector preservation and learned readout rates on continuous teachers."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return [_general_response_rate_case(seed) for seed in seeds]


def _general_response_rate_case(seed):
    rng=np.random.default_rng(seed);n=800;d=6
    x=rng.uniform(-1.,1.,size=(n,d))
    truth=np.column_stack((np.tanh(1.7*x[:,0]),x[:,1]*x[:,2],x[:,3]*x[:,4],
                           np.cos(x[:,2]+x[:,4]),x[:,3],x[:,5]))
    mix=np.linalg.qr(rng.normal(size=(d,d)))[0]
    h=truth@mix+3.
    scalar=np.linalg.solve(mix,np.array([.7,-1.1,1.2,0.,0.,0.]))
    W=np.vstack((scalar,rng.normal(size=(d-1,d))))
    b=rng.normal(size=d)
    target=h@W.T+b;y=target[:,0]
    tr,va,te=np.split(rng.permutation(n),[430,600])
    scales=target[tr].std(0)
    records={}
    for name,fit in [('projection',fit_projection_response_sae),('regions',fit_regional_response_sae),
                      ('local',fit_local_response_sae)]:
        initial,info=fit(x[tr],h[tr],y[tr],seed=seed,width=4*d)
        _,base,_=train_native_rate_sae(h[tr],h[va],W,b,start=initial,topk=d,rounds=0,
                                       epsilon=.25,calibration_factor=.8)
        p,packet,meta=fit_response_rate_sae(x[tr],h[tr],y[tr],h[va],W,b,seed=seed,method=name)
        k=len(info['detectors'])
        before=matched_sae_codes(h[te],initial,d)[:,:k]
        after=matched_sae_codes(h[te],p,d)[:,meta['named_ids']]
        err=float(np.max(np.abs(before-after),initial=0.))
        if err>1.e-6:
            raise ArithmeticError('A fixed detector changed on untouched test observations.')
        deployed=apply_rate_sae_readout(p,h[te],packet['heads'],topk=d)
        errors=np.sqrt(np.mean((deployed-target[te])**2,axis=0))/scales
        records[name]=dict(named=k,before_bits=int(base['bits']),after_bits=int(packet['bits']),
            conditional_saved_bits=int(base['bits']-packet['bits']),
            max_test_named_difference=err,worst_row_test_nrmse=float(max(errors)),
            test_pass=bool(np.all(errors<=.25)),calibration_pass=bool(meta['completion']['calibration']['fit_and_validation_passed']),
            completion=meta['completion']['choice'])
    return dict(seed=int(seed),fit=len(tr),calibration=len(va),test=len(te),records=records)


# %% General feature study / continuous
# %% Continuous factor mixtures and observation-pair controls
def _difference_factor_alignment(zcal, fcal, ztest, ftest):
    """Match distinct signed coordinates on calibration states; score the frozen assignment on test."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    def correlation(a, b):
        a = a - a.mean(0)
        b = b - b.mean(0)
        scale = np.maximum(np.linalg.norm(a, axis=0)[:, None] * np.linalg.norm(b, axis=0), 1.e-30)
        return a.T @ b / scale

    calibration = correlation(zcal, fcal)
    units, factors = linear_sum_assignment(-np.abs(calibration))
    signed = np.sign(calibration[units, factors]) * correlation(ztest, ftest)[units, factors]
    return float(signed.mean())


def _difference_continuous_C(model, hidden_cal, hidden_test, targets, *, tolerance=.1):
    """Cost conditional on the dictionary, in the signed d-coordinate affine packet format.

    Rank the analytical fixed C coefficients by their calibration RMS contributions.
    Send the shortest prefix meeting .75*tolerance in calibration. Audit the selected
    coefficients and fitted intercept, as binary32 numbers, on untouched inputs.
    """
    import numpy as np
    dimension = hidden_cal.shape[1]
    axes = paired_feature_values(np.eye(dimension), model) - paired_feature_values(np.zeros((1,dimension)), model)
    C = np.linalg.solve(axes, targets.T).T
    sc = paired_feature_values(hidden_cal, model)
    st = paired_feature_values(hidden_test, model)
    yc = hidden_cal @ targets.T
    yt = hidden_test @ targets.T
    f_mean = sc.mean(0)
    f_scale = sc.std(0)
    compressed = []
    for j, row in enumerate(C):
        importance = np.abs(row) * f_scale
        order = np.argsort(-importance, kind='stable')
        denom = max(float(yc[:, j].std()), 1.e-12)
        for count in range(dimension + 1):
            idx = np.sort(order[:count])
            weights = row[idx].astype(np.float32)
            intercept = float(np.float32(yc[:, j].mean() - f_mean[idx] @ weights))
            pred = sc[:, idx] @ weights + intercept
            if np.sqrt(np.mean((pred - yc[:, j])**2)) <= .75*tolerance*denom or count == dimension:
                break
        message, nbits = rate_sae_encode_head(dimension, idx, weights, intercept)
        support, coefficients, bias = rate_sae_decode_head(dimension, message)
        prediction = st[:, support] @ coefficients + bias
        nrmse = float(np.sqrt(np.mean((prediction - yt[:, j])**2))/denom)
        compressed.append((count, nbits, nrmse))
    counts, bits, errors = np.asarray(compressed).T
    return dict(mean_terms=float(counts.mean()), total_bits=int(bits.sum()),
                mean_bits_per_row=float(bits.mean()), worst_nrmse=float(errors.max()),
                passing_rows=int((errors<=tolerance).sum()), rows=len(targets))


def _difference_continuous_trial(seed, methods):
    import numpy as np
    rng = np.random.default_rng(seed)
    d = 6
    def rotation():
        q,r = np.linalg.qr(rng.normal(size=(d,d)))
        return q * np.where(np.diag(r) < 0, -1., 1.)
    left, right = rotation(), rotation()
    mix = left @ np.diag(np.linspace(.72, 1.45, d)) @ right
    orthogonal = left @ right
    ordinary = rng.normal(size=(1200+500+1200,d))
    fit, cal, test = np.split(ordinary,[1200,1700])
    first = rng.normal(size=(2200,d))
    second = rng.normal(size=(2200,d))
    changes = np.argsort(rng.random(size=first.shape),axis=1)
    pair_train = np.arange(1200)
    pair_test = np.arange(1200,2200)
    shuffle = rng.permutation(pair_train)
    noise_fit, noise_cal, noise_test = [rng.normal(size=r.shape) for r in (fit,cal,test)]
    noise_before, noise_after = [rng.normal(size=first.shape) for _ in range(2)]
    sparse_rows = np.zeros((12,d))
    for row in sparse_rows:
        ids = rng.choice(d, size=2, replace=False)
        row[ids] = rng.choice([-1.,1.],size=2)*rng.uniform(.65,1.35,size=2)
    dense_rows = rng.normal(size=(12,d))
    rows = []
    scenarios = [('single_change',1,0.,False,False),('two_changes',2,0.,False,False),
                 ('noisy_change',1,.06,False,False),('nonlinear_twist',1,0.,True,False),
                 ('shuffled_pairing',1,0.,False,False),('isotropic_unpaired',d,0.,False,True)]

    for scenario, changes_per_pair, noise, twist, isotropic in scenarios:
        basis = orthogonal if isotropic else mix
        def observe(factors, errors):
            if twist:
                # Smooth invertible nonlinear rotation. Its angle is another unknown Gaussian factor.
                rotated = factors.copy()
                cosine, sine = np.cos(1.6*factors[:,0]),np.sin(1.6*factors[:,0])
                for j in (1,3):
                    rotated[:,j] = cosine*factors[:,j]-sine*factors[:,j+1]
                    rotated[:,j+1] = sine*factors[:,j]+cosine*factors[:,j+1]
                factors = rotated
            return factors @ basis + noise*errors

        before = observe(first, noise_before)
        changed = first.copy()
        ids = changes[:, :changes_per_pair]
        np.put_along_axis(changed,ids,np.take_along_axis(second,ids,axis=1),axis=1)
        after = observe(changed, noise_after)
        hfit, hcal, htest = [observe(s,e) for s,e in ((fit,noise_fit),(cal,noise_cal),(test,noise_test))]
        after_train = after[shuffle] if scenario=='shuffled_pairing' else after[pair_train]
        W_sparse = np.linalg.solve(basis,sparse_rows.T).T
        W_dense = np.linalg.solve(basis,dense_rows.T).T
        geometry = dict(scenario=scenario, seed=int(seed), dimension=d, train_pairs=len(pair_train),
                        test_pairs=len(pair_test), factors_replaced=changes_per_pair)
        for method in methods:
            # Both W matrices and all semantic labels are reserved for scoring.
            m = fit_difference_sae(hfit,before[pair_train],after_train,seed=seed,method=method)
            zcal,ztest = [paired_feature_values(h,m) for h in (hcal,htest)]
            score = score_difference_sae(m,before[pair_test],after[pair_test],W=W_dense,k=1)
            row = dict(geometry, method=method,
                       factor_correlation=_difference_factor_alignment(zcal,cal,ztest,test),
                       one_edit=score,
                       sparse_W=_difference_continuous_C(m,hcal,htest,W_sparse),
                       dense_W=_difference_continuous_C(m,hcal,htest,W_dense))
            if changes_per_pair==2:
                row['two_edits'] = score_difference_sae(m,before[pair_test],after[pair_test],W=W_dense,k=2)
            rows.append(row)
    return rows


def run_difference_continuous_study(seeds=range(85271,85279), methods=None):
    """Recover continuous hidden factors from unnamed state pairs across independent mixtures."""
    from threadpoolctl import threadpool_limits
    if methods is None:
        methods=('identity','pca','activation_ica','difference_pca','difference_ica','sparse_changes')
    seeds=list(seeds)
    with threadpool_limits(limits=1):
        records = [record for seed in seeds for record in _difference_continuous_trial(seed,methods)]
    return dict(protocol=dict(
        seeds=[int(s) for s in seeds], dimensions=6,
        hidden='Continuously valued invertible hidden mixture with singular values .72 to 1.45. The isotropic null uses an orthogonal mixture.',
        fit='1200 independent ordinary states and 1200 unlabeled state pairs. A random subset of latent Gaussian coordinates is independently resampled. Input factors, intervention IDs, and W are unavailable to all learners.',
        test='Independent 500 ordinary calibration states, 1200 ordinary test states and 1000 test pairs. Correlation uses one-to-one assignment and signs fixed on calibration data.',
        regimes='Single and double changes, independent observation noise SD .06, smooth context-dependent nonlinear rotations, shuffled training partners with genuine test pairs, and a rotationally invariant independent-pair negative control.',
        readout='Two independent twelve-row fixed W maps, with either two coefficients per row or dense coefficients in the physical pre-mixing system. In the twist case that system is the warped observation, distinct from the planted factors. Row cost uses signed coordinates with the d-dimensional project binary32 support/intercept codec, conditional on the dictionary; tolerance .1 held-out output-standard-deviation units. No W was used to select a dictionary.'),
        records=records)


# %% General feature study / view_controls
def _general_view_match(codes,targets,train,test):
    """Distinct unit assignment and signs fixed on train, coefficient reported on test."""
    from scipy.optimize import linear_sum_assignment
    def center(q):
        a=q-q.mean(0)
        return a/np.maximum(1.e-12,np.linalg.norm(a,axis=0))
    if not codes.shape[1]:
        return 0.
    train_corr=center(codes[train]).T@center(targets[train])
    learned,true=linear_sum_assignment(-np.abs(train_corr))
    test_corr=center(codes[test]).T@center(targets[test])
    return float(np.sum(np.sign(train_corr[learned,true])*test_corr[learned,true])/targets.shape[1])


def _general_view_readout(z,axes,weights,y,tr,te,budgets=(1,2,4)):
    """Keep original C coefficients, with an intercept fitted on training examples."""
    from itertools import combinations
    load=axes@weights
    contrib=(z-z[tr].mean(0))*load
    target=y-y[tr].mean()
    ans={}
    for k in sorted(set(min(z.shape[1],k) for k in budgets)):
        choices=list(combinations(range(z.shape[1]),k))
        error=[np.mean((contrib[tr][:,g].sum(1)-target[tr])**2) for g in choices]
        keep=choices[int(np.argmin(error))]
        pred=contrib[te][:,keep].sum(1)
        ans[str(k)]=float(np.sqrt(np.sum((pred-target[te])**2)/np.sum(target[te]**2)))
    return ans


def _general_view_case(seed,projection_only=False):
    rng=np.random.default_rng(seed)
    ntr,nte,d=960,640,6
    x=rng.uniform(-1.,1.,(ntr+nte,d));tr=np.arange(ntr);te=np.arange(ntr,ntr+nte)
    # These generating components are used only to synthesize h and for offline matching.
    latent=np.column_stack((
        np.tanh(1.5*x[:,0]),
        x[:,1]*x[:,2],
        (x[:,3]+.15)*(x[:,4]-.10),
        x[:,0]*x[:,2]+.30*(x[:,0]**2-1/3),
        np.sin(1.3*x[:,1]+1.7*x[:,4]),
        x[:,5]+.30*x[:,0]+.25*x[:,3]))
    center=latent[tr].mean(0);scale=latent[tr].std(0)
    lat=(latent-center)/scale
    r=np.linalg.qr(rng.standard_normal((d,d)))[0]
    s=np.linalg.qr(rng.standard_normal((d,d)))[0]
    mix=r@np.diag(np.geomspace(.75,1.75,d))@s
    h=lat@mix+12.
    # A single observed response from a known linear readout of this mixed state.
    coef=np.r_[rng.choice([-1.,1.],size=4)*rng.uniform(.8,1.2,size=4),0.,0.]
    w=np.linalg.solve(mix,coef)
    y=(h-12.)@w
    rotation=np.linalg.qr(rng.standard_normal((d,d)))[0]
    shuffled=y[tr][rng.permutation(len(tr))]
    rows={}
    methods=('projection','projection_rotated','projection_shuffled') if projection_only else (
        'identity','activation_ica','native_views','rotated_views','shuffled_views','crossfit_views','crossfit_rotated','crossfit_shuffled')
    for name in methods:
        if name in ('identity','activation_ica'):
            model=fit_difference_sae(h[tr],h[tr],h[tr],w[None,:],seed=seed,method=name)
            meta=None
        else:
            views=x@rotation if 'rotated' in name else x
            yy=shuffled if 'shuffled' in name else y[tr]
            if projection_only:
                model,meta=fit_projection_response_sae(views[tr],h[tr],yy,seed=seed,width=4*d)
            else:
                model,meta=fit_local_response_sae(views[tr],h[tr],yy,seed=seed,width=4*d,
                                                  strategy='crossfit' if name.startswith('crossfit') else 'residual')
        z=paired_feature_values(h,model);atoms=model['P'][:,:d].T
        reconstruct=z@atoms+model['d']
        named=d if meta is None else len(meta['detectors'])
        # All four factors count; missing named detectors yield zero matched credit.
        # Signed coordinates compare the same paired representation across methods.
        score=_general_view_match(z[:,:named],lat[:,:4],tr,te)
        relu=_general_view_match(np.maximum(z[:,:named],0.),lat[:,:4],tr,te)
        both=_general_view_match(z,lat[:,:4],tr,te)
        changes=np.abs((atoms@w)*z[tr].std(0))
        fanin=float(changes.sum()**2/(changes@changes))
        native_error=float(np.sqrt(np.mean(((reconstruct[te]-h[te])@w)**2))/np.std(y[te]))
        rows[name]=dict(named_axes=named,groups=[] if meta is None else meta['groups'],
            named_signed_alignment=score,named_relu_alignment=relu,all_signed_alignment=both,
            full_response_nrmse=native_error,effective_C_fanin=fanin,
            sparse_C_test_nrmse=_general_view_readout(z,atoms,w,y,tr,te))
    return dict(seed=int(seed),train=ntr,test=nte,frozen_response_coefficients=coef.tolist(),methods=rows)


def run_general_view_controls(seeds=(257977,282491,293831,302123,319543,331447)):
    """Test the same local-response estimator without supplying pairs or named targets."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        rows=[_general_view_case(s) for s in seeds]
    return dict(protocol=dict(inputs=6,hidden=6,signal_components=4,nuisance_components=2,
                y='One scalar frozen linear output of the mixed hidden state.',
                components='tanh(1.5 x0), x1*x2, (x3+.15)(x4-.10), x0*x2+.30(x0^2-1/3).',
                nuisance='sin(1.3*x1+1.7*x4), x5+.30*x0+.25*x3.',
                sampling='Independent uniform inputs on [-1,1]. Signs, response weights and dense hidden mixing vary by seed. All generating components standardized on training only. Three local-response arms share identical hidden state, response on test, splits and hyperparameters.',
                controls='Orthogonally rotate all six observed coordinates before group fitting, or permute the scalar response among training samples. Identity and activation ICA avoid regression altogether.',
                metrics='One-to-one signed Pearson matching and orientation fixed using training components after the blind models freeze; metrics use 640 untouched samples per seed. For local views only its named axes count in named scores. All-signed scores use all axes. For sparse C select a fixed k-term subset and intercept on train, keep the original C weights and report test response NRMSE. Effective fan-in uses the participation ratio of absolute native readout weights times training coordinate standard deviations.'),records=rows)


# %% General feature study / digits
def _paired_digit_views(images,rng):
    """Generate three local transformations per original image, with random sign and amplitude."""
    from scipy.ndimage import maximum_filter,minimum_filter
    n=len(images)
    footprint=np.array([[False,True,False],[True,True,True],[False,True,False]])[None,:,:]
    views=[]
    for axis in (2,1,None):
        signs=rng.choice([-1,1],size=n)
        strength=rng.uniform(.4,.9,size=(n,1,1))
        if axis is None:
            plus=maximum_filter(images,footprint=footprint,mode='constant',cval=0.)
            minus=minimum_filter(images,footprint=footprint,mode='constant',cval=0.)
        else:
            plus=np.roll(images,1,axis=axis);minus=np.roll(images,-1,axis=axis)
            if axis==2:
                plus[:,:,0]=0.;minus[:,:,-1]=0.
            else:
                plus[:,0,:]=0.;minus[:,-1,:]=0.
        alternate=np.where(signs[:,None,None]>0,plus,minus)
        views.append((1.-strength)*images+strength*alternate)
    return np.tile(images,(3,1,1)),np.concatenate(views),np.repeat(np.arange(3),n)


def _paired_digit_attributes(images):
    """Independent measurements on each original image, computed after dictionary training."""
    mass=images.sum(axis=(1,2))
    coords=np.arange(images.shape[1],dtype=float)
    return np.column_stack((images.sum(1)@coords/mass,images.sum(2)@coords/mass,mass/64.))


def _paired_digit_audits(model,validation,test,hval,htest,aval,atest):
    from scipy.optimize import linear_sum_assignment
    def normcols(o):
        u=o-o.mean(axis=0);return u/np.maximum(np.linalg.norm(u,axis=0),1.e-12)
    va,vb,vl=validation
    ta,tb,tl=test
    width=va.shape[1]
    gain=np.linalg.norm(model['P'][:,:width],axis=0)
    def effect(a,b):
        return np.abs(paired_feature_values(b,model)-paired_feature_values(a,model))*gain
    val=effect(va,vb);tt=effect(ta,tb)
    val_rate=val.mean(0)
    val_rel=val/np.maximum(val_rate,1.e-12)
    hi=np.stack([val_rel[vl==k].mean(0) for k in range(3)])
    label_ids,axis_ids=linear_sum_assignment(-hi)
    by_class=axis_ids[np.argsort(label_ids)]
    chosen=(tt/np.maximum(val_rate,1.e-12))[:,by_class].argmax(1)
    acc_by=[float(np.mean(chosen[tl==k]==k)) for k in range(3)]
    zv=paired_feature_values(hval,model);zt=paired_feature_values(htest,model)
    vcoef=normcols(aval).T@normcols(zv)
    meas,units=linear_sum_assignment(-np.abs(vcoef))
    tecoef=normcols(atest).T@normcols(zt);corr=np.sign(vcoef[meas,units])*tecoef[meas,units]
    return dict(operation_accuracy=float(np.mean(acc_by)),operation_by_kind=acc_by,operation_axes=by_class.tolist(),
                attribute_alignment=float(corr.mean()),attribute_correlations=corr.tolist(),
                attribute_axes=units.tolist())


def run_difference_digits_case(seed=80611,*,heldout_transforms=False):
    """One grammar-free evaluation on disjoint source images. Writer identities are unavailable."""
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits
    import warnings
    dataset=load_digits()
    images=np.asarray(dataset.images,dtype=float)/16.;labels=dataset.target
    tr,rest=train_test_split(np.arange(len(labels)),train_size=.6,stratify=labels,random_state=seed)
    va,te=train_test_split(rest,test_size=.5,stratify=labels[rest],random_state=seed+1)
    with threadpool_limits(1),warnings.catch_warnings():
        warnings.simplefilter('ignore',category=ConvergenceWarning)
        clf=MLPClassifier(hidden_layer_sizes=(12,),activation='tanh',solver='adam',max_iter=210,
                         alpha=.001,batch_size=96,random_state=seed+2).fit(images[tr].reshape(len(tr),-1),labels[tr])
        def hidden(v):
            return np.tanh(v.reshape(len(v),-1)@clf.coefs_[0]+clf.intercepts_[0])
        def package(index,offset):
            aa,bb,kind=_paired_digit_views(images[index],np.random.default_rng(seed+offset))
            return hidden(aa),hidden(bb),kind
        fit=package(tr,3);validation=package(va,4);test=package(te,5)
        hclean=hidden(images[tr]);source=np.concatenate((hclean,fit[1]));W=clf.coefs_[-1].T
        # An observations-only control pairs each clean embedding with its three nearest clean neighbors.
        from sklearn.neighbors import NearestNeighbors
        neighbors=NearestNeighbors(n_neighbors=3).fit(hclean).kneighbors(return_distance=False)
        obs_a=np.repeat(hclean,3,axis=0);obs_b=hclean[neighbors.ravel()]
        hval=hidden(images[va]);htest=hidden(images[te]);aval=_paired_digit_attributes(images[va]);atest=_paired_digit_attributes(images[te])
        shuffled=fit[1][np.random.default_rng(seed+7).permutation(len(fit[1]))]
        if heldout_transforms:
            return _difference_digits_transfer(seed,fit,validation,test,hclean,source,obs_a,obs_b,W,hval,htest,aval,atest,te)
        output={}
        methods=['identity','pca','activation_ica','readout','difference_pca','difference_ica','sparse_changes','sparse_changes_compact','shuffled_pairs','observational_neighbors']
        for name in methods:
            method='sparse_changes' if name in ('shuffled_pairs','observational_neighbors') else name
            training_source=hclean if name=='observational_neighbors' else source
            a,b=(obs_a,obs_b) if name=='observational_neighbors' else (fit[0],shuffled if name=='shuffled_pairs' else fit[1])
            model=fit_difference_sae(training_source,a,b,W=W,seed=seed,method=method)
            checks=_paired_digit_audits(model,validation,test,hval,htest,aval,atest)
            scores={str(k):score_difference_sae(model,test[0],test[1],W=W,k=k) for k in (1,3)}
            bias=clf.intercepts_[-1]
            argmax=lambda v:v.argmax(1)
            _,packet,cal=train_native_rate_sae(hclean,hval,W,bias,start=model,decision=argmax,topk=12,rounds=0)
            scales=(hclean@W.T+bias).std(0);scales=np.where(scales>1.e-12,scales,1.)
            reference=max(float(np.sqrt(hclean.var(0).mean())),1.e-12)
            def evaluate_packet(states):
                return _matrix_eval(states,model,W,bias,12,scales,reference,argmax,[packet],.25)[0]
            output[name]=dict(**checks,pair_scores=scores,readout_bits=int(packet['bits']),
                 packet_clean_test=evaluate_packet(htest),packet_transformed_test=evaluate_packet(test[1]),
                 packet_validation_feasible=bool(cal['fit_and_validation_passed']))
        labels_transformed=np.tile(labels[te],3)
        predicted=(test[1]@W.T+clf.intercepts_[-1]).argmax(1)
        original=(test[0]@W.T+clf.intercepts_[-1]).argmax(1)
        return dict(transformed_teacher_accuracy_by_kind=[float(np.mean(predicted[test[2]==k]==labels_transformed[test[2]==k])) for k in range(3)],
                    transformed_teacher_class_change_by_kind=[float(np.mean(predicted[test[2]==k]!=original[test[2]==k])) for k in range(3)],
                    seed=seed,fit_images=len(tr),validation_images=len(va),test_images=len(te),
                    fit_pairs=len(fit[0]),test_pairs=len(test[0]),hidden_dimension=12,teacher_accuracy=float(
                    clf.score(images[te].reshape(len(te),-1),labels[te])),
                    split_indices=[ind.tolist() for ind in (tr,va,te)],methods=output)


def run_difference_digits_study(seeds=(80611,82939,87383,91411)):
    """Compare independently learned digit networks and matched grammar-free SAE baselines."""
    return dict(protocol=dict(dataset='UCI optical recognition of handwritten digits, scikit-learn load_digits',
        split='60/20/20 stratified separate source image indices. Repeated splits can reuse images across seeds. Writer identities unavailable.',
        teacher='12-dimensional tanh classifier, trained only on clean fitting images using digit labels. Its ten output rows supply W. The SAE sees no labels.',
        transforms=['horizontal translation','vertical translation','stroke dilation or erosion'],
        training='Pooled unlabeled relative changes. Each image supplies three pairs with independent signs and amplitudes. Shuffling targets preserves both marginals. An observations-only alternative uses three nearest distinct clean fitting images per original, measured in hidden space. These alternative dictionaries never see a transformed image.',
        operation_audit='Choose three distinct axes by matching each transformation to its validation mean absolute change, normalized by the per-axis mean across operations. On a new pair the strongest normalized change among these axes predicts the operation; chance 1/3.',
        attribute_audit='On clean validation images match distinct signed axes to image horizontal centroid, vertical centroid, and total ink by absolute correlation. Freeze signs and matches on the test split.',
        readout_cost='Existing finite sparse-row codec for the complete W on the original positive/negative ReLU slots. Fit and calibrate on clean training and validation images using zero class flips and maximum normalized row RMS of .2. Test uses zero flips and .25 on clean images; also report novel transformed inputs.',
        independent_unit='Teacher and train/validation/test image split; images overlap across the four repeats.'),cases=[run_difference_digits_case(seed) for seed in seeds])


def _difference_digits_transfer(seed,fit,validation,test,hclean,source,obs_a,obs_b,W,hval,htest,aval,atest,test_indices):
    """Measure edit error on an operation family absent from every dictionary fitting pair."""
    families=['horizontal','vertical','stroke']
    result={}
    def evaluate(name,method,reference,aa,bb):
        model=fit_difference_sae(reference,aa,bb,W=W,seed=seed,method=method)
        values={}
        for i,kind in enumerate(families):
            rows=test[2]==i
            values[kind]={str(k):score_difference_sae(model,test[0][rows],test[1][rows],W=W,k=k) for k in (1,3)}
        op=_paired_digit_audits(model,validation,test,hval,htest,aval,atest)
        result[name]=dict(per_test_operation=values,operation_accuracy=op['operation_accuracy'],operation_by_kind=op['operation_by_kind'])
    evaluate('identity','identity',hclean,obs_a,obs_b)
    evaluate('observational_neighbors','sparse_changes',hclean,obs_a,obs_b)
    for method in ['difference_ica','sparse_changes']:
        evaluate(method+'_all',method,source,fit[0],fit[1])
        for i,kind in enumerate(families):
            keep=fit[2]!=i
            # Exclude the withheld augmented images from the marginal-state input as well.
            bb=fit[1][keep]
            evaluate(method+'_omit_'+kind,method,np.concatenate((hclean,bb)),fit[0][keep],bb)
    return dict(seed=int(seed),test_indices=test_indices.tolist(),case_count_per_operation=len(test_indices),methods=result)


def run_difference_digits_transfer(seeds=(80611,82939,87383,91411)):
    """Leave one entire transformation family out; evaluate on the original disjoint test images."""
    return dict(protocol='For each of the original four teacher seeds, remove the selected operation from every fitting pair and all marginal-state examples used for fitting. The optimizer sees only the remaining unlabeled pairs. Test one- and three-coordinate approximations on each of the three operations on disjoint source images. Original, observations-only, and all-operation fits are matched controls. The optional operation-ID probe uses labeled validation pairs only after the dictionary is frozen.',
                cases=[run_difference_digits_case(seed,heldout_transforms=True) for seed in seeds])


# %% General feature study / measured
# %% Four-fold evaluation on a measured numeric regression dataset
def _difference_measured_short_reads(code, response, fit, cal, test, allowed):
    """Fit slopes on fit rows and choose a support by separate calibration MSE."""
    from itertools import combinations
    import numpy as np
    allowed = list(allowed)
    answers = []
    for budget in (1, 2):
        best = None
        for size in range(min(budget, len(allowed))+1):
            for ids in combinations(allowed,size):
                x = np.column_stack([np.ones(len(code)), code[:,ids]])
                coef = np.linalg.lstsq(x[fit],response[fit],rcond=1.e-8)[0]
                # Score the float32 head that will actually be used.
                coef = coef.astype(np.float32)
                key = (float(np.mean((x[cal] @ coef - response[cal])**2)),len(ids),ids)
                if best is None or key < best[0]:
                    best = key, ids, coef, x[test] @ coef
        _, ids, coef, pred = best
        answers.append(dict(budget=budget, coordinates=list(ids), coefficients=coef.tolist(),
                            predictions=pred.tolist()))
    return answers


def _difference_measured_names(inputs, code, groups, fit, test):
    """Check held-out single-unit predictability from its nominated group of measured inputs."""
    from itertools import combinations
    import numpy as np
    if not groups:
        return []
    tabs = [_view_spline(inputs[:,j],np.unique(np.quantile(inputs[fit,j],[0,.25,.5,.75,1.])))
            for j in range(inputs.shape[1])]
    checks = []
    for j, group in enumerate(groups):
        positive = np.maximum(0.,code[:,j])
        denominator = float(np.sum((positive[test]-positive[test].mean())**2))
        if denominator < 1.e-10:
            checks.append(dict(group=list(group),heldout_r2=None,alternative_median_r2=None))
            continue
        scores = {}
        for subset in combinations(range(inputs.shape[1]),len(group)):
            design = _view_design(tabs,subset)
            center = design[fit].mean(0)
            design = design - center
            ymean = positive[fit].mean()
            lhs = design[fit].T@design[fit] + .25*np.eye(design.shape[1])
            coeff = np.linalg.solve(lhs,design[fit].T@(positive[fit]-ymean))
            prediction = ymean + design[test]@coeff
            scores[subset] = float(1.-np.sum((positive[test]-prediction)**2)/denominator)
        own = scores.pop(tuple(group))
        checks.append(dict(group=list(group),heldout_r2=own,alternative_median_r2=float(np.median(list(scores.values()))),
                           rank=1+sum(v>own for v in scores.values()),candidate_count=1+len(scores)))
    return checks


def run_difference_measured_study(seed=51857):
    """Patient-disjoint test predictions from an 8-unit regressor on continuous observations."""
    import numpy as np
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import KFold, train_test_split
    from sklearn.neural_network import MLPRegressor
    from threadpoolctl import threadpool_limits
    data = load_diabetes(scaled=False)
    raw = np.asarray(data.data, dtype=float)
    targets = np.asarray(data.target,dtype=float)
    folds = KFold(n_splits=4,shuffle=True,random_state=seed)
    result = []
    with threadpool_limits(1):
        for fold,(available,test) in enumerate(folds.split(raw)):
            fit,cal = train_test_split(available,test_size=.20,random_state=seed+fold+1)
            raw_scale = np.maximum(raw[fit].std(0),1.e-12)
            inputs=(raw-raw[fit].mean(0))/raw_scale
            y_mean,y_scale = targets[fit].mean(), targets[fit].std()
            teacher=MLPRegressor(hidden_layer_sizes=(8,),activation='tanh',solver='lbfgs',alpha=5.,
                                 tol=1.e-7,max_iter=1000,random_state=seed+fold)
            teacher.fit(inputs[fit],(targets[fit]-y_mean)/y_scale)
            h = np.tanh(inputs@teacher.coefs_[0]+teacher.intercepts_[0])
            native = teacher.predict(inputs)*y_scale+y_mean
            W=teacher.coefs_[1].T*y_scale
            intercept = teacher.intercepts_[1]*y_scale+y_mean
            if not np.allclose(native,(h@W.T+intercept).ravel()):
                raise ArithmeticError('Native teacher export changed its regression response')
            outputs={}
            shuffle = np.random.default_rng(seed+91+fold).permutation(len(fit))
            for name in ('identity','pca','activation_ica','readout','local_response','shuffled_response'):
                if name in ('local_response','shuffled_response'):
                    train_y=native[fit] if name=='local_response' else native[fit][shuffle]
                    m,info = fit_local_response_sae(inputs[fit],h[fit],train_y,seed=seed+fold,max_group=3,
                                                   max_components=8,width=32)
                    allowed = range(len(info['detectors']))
                else:
                    m=fit_difference_sae(h[fit],h[fit],h[fit],W=W,seed=seed+fold,method=name)
                    allowed=range(8)
                    info=dict(groups=[],detectors=[])
                code=paired_feature_values(h,m)
                reconstruction=code@np.asarray(m['P'],float)[:,:8].T+m['d']
                full=(reconstruction[test]@W.T+intercept).ravel()
                nominated=[info['groups'][det['component']]['inputs'] for det in info['detectors']]
                outputs[name]=dict(
                    input_label_audit=_difference_measured_names(inputs,code,nominated,fit,test),
                    allowed=list(allowed), proposed_groups=[g['inputs'] for g in info['groups']],
                    named_input_groups=nominated,
                    max_abs_full_hidden_error=float(np.max(np.abs(reconstruction[test]-h[test]))),
                    max_abs_full_readout_error=float(np.max(np.abs(full-native[test]))),
                    named_heads=_difference_measured_short_reads(code,native,fit,cal,test,allowed),
                    all_axes_heads=_difference_measured_short_reads(code,native,fit,cal,test,range(8)))
            result.append(dict(fold=fold, fit_patients=len(fit),cal_patients=len(cal),test_indices=test.tolist(),
                               target=targets[test].tolist(),teacher=native[test].tolist(),methods=outputs))

    true=np.concatenate([c['target'] for c in result])
    teacher_y=np.concatenate([c['teacher'] for c in result])
    def r2(y,pred):
        return float(1.-np.sum((y-pred)**2)/np.sum((y-y.mean())**2))
    summary={}
    for method in result[0]['methods']:
        stats={}
        for kind in ('named_heads','all_axes_heads'):
            by_budget={}
            for k in range(2):
                pred=np.concatenate([c['methods'][method][kind][k]['predictions'] for c in result])
                by_budget[str(k+1)]=dict(r2_vs_teacher=r2(teacher_y,pred),
                    r2_vs_measured_target=r2(true,pred),rmse_vs_teacher=float(np.sqrt(np.mean((pred-teacher_y)**2))),
                    fold_r2_vs_teacher=[r2(np.asarray(c['teacher']),np.asarray(c['methods'][method][kind][k]['predictions'])) for c in result])
            stats[kind]=by_budget
        summary[method]=stats
    return dict(protocol=dict(dataset='scikit-learn load_diabetes(scaled=False), numerical prediction benchmark, 442 records, 10 input descriptors.',
        seed=int(seed),raw_variables=list(data.feature_names),
        folds='4 patient-disjoint outer test folds. Remaining 75% patients divided 80/20 into fitting/calibration. No test examples determine the standardization, MLP, local views, head slopes or chosen support.',
        target='A quantitative disease-progression score. Outcomes train only the frozen 8-unit tanh regression MLP. All SAEs and sparse surrogate heads see the frozen model responses or hidden states.',
        readout='Fit ordinary affine heads on fitting rows for every subset of <=1 or <=2 signed coordinates, choose on calibration MSE, evaluate on untouched test patients. For the local methods, report the named leading coordinates separately from searching all eight coordinates. Identity/ICA/PCA/readout can use all eight. A signed coordinate corresponds to the difference of two rectified SAE slots.',
        input_label_audit='For each nominated positive unit, fit a ridge tensor-spline on that input group using fitting patients. Compare its untouched-patient R2 to all different groups of the same arity for that same unit. The compared subsets were fixed before testing.',
        control='Shuffling frozen responses within fitting patients preserves their marginal distribution. A W-aligned coordinate gives a trivial exact affine scalar readout. The dataset supplies no annotated latent-feature ground truth.'),
        teacher_r2_vs_measured_target=r2(true,teacher_y),teacher_rmse_vs_measured_target=float(np.sqrt(np.mean((true-teacher_y)**2))),
        summary=summary,cases=result)


# %% General feature study / logic
def _difference_bit_pairs(x,indices,seed):
    """Pairs differing in one observed coordinate, restricted to supplied examples."""
    rng=np.random.default_rng(seed)
    local=x[indices]
    i,j=np.where(np.triu(np.count_nonzero(local[:,None,:]!=local[None,:,:],axis=2)==1,k=1))
    reverse=rng.random(len(i))<.5
    return indices[np.where(reverse,j,i)],indices[np.where(reverse,i,j)]


def _difference_logic_job(job):
    phase,family,case=job
    if phase=='new':
        seed=2749163+193*case+(8267 if family=='CNF' else 0)
        bits,formula,truth,labels=_ext_logic_formula(family,case,seed)
        weights,ex,_,_=_tc_fit_network(1.5*bits,labels,seed+290481)
        pred=ex['logits'].argmax(1)
        if not np.array_equal(labels,pred):raise ArithmeticError('Teacher truth mismatch')
        tr,va,te=np.split(np.random.default_rng(seed+7311).permutation(len(bits)),[128,192])
        sample=dict(bits=bits,h=ex['h1'],out=pred,w=weights,truth=truth,fit=tr,val=va,test=te,case=case,seed=seed,phase=phase,family=family)
    else:
        sample=make_single_sae_case(phase,family,case)
    return _difference_logic_case(sample)


def _difference_logic_case(case):
    x,h,y,w,truth,tr,va,te=[case[k] for k in ('bits','h','out','w','truth','fit','val','test')]
    tr,va,te=map(np.asarray,(tr,va,te));seed=case['seed'];d=h.shape[1]
    edges=_difference_bit_pairs(x,tr,seed);tests=_difference_bit_pairs(x,te,seed+1)
    a,b=edges;i,j=tests
    models={'original':bipolar_sae_from_basis(np.eye(d),4*d,d)}; info={}
    for name in ('identity','pca','activation_ica','difference_ica','sparse_changes','sparse_changes_compact','shuffled_pairs'):
        selected='sparse_changes' if name=='shuffled_pairs' else name
        right=np.random.default_rng(seed+45).permutation(b) if name=='shuffled_pairs' else b
        models[name]=fit_difference_sae(h[tr],h[a],h[right],W=w['W2'],seed=seed,method=selected)
    from scipy.spatial.distance import cdist
    dist=cdist(h[tr],h[tr]);np.fill_diagonal(dist,np.inf)
    nearest=tr[np.argmin(dist,axis=1)]
    models['hidden_neighbors']=fit_difference_sae(h[tr],h[tr],h[nearest],W=w['W2'],seed=seed)
    # Weight by numerical teacher-response changes. This applies to any scalar/vector response.
    dy=np.abs(y[a].astype(float)-y[b].astype(float))
    rng=np.random.default_rng(seed+872)
    prob=.20+dy/max(np.mean(dy),1.e-8)
    take=rng.choice(len(a),size=len(a),p=prob/prob.sum())
    models['response_weighted_pairs']=fit_difference_sae(h[tr],h[a[take]],h[b[take]],W=w['W2'],seed=seed)
    # Both procedures see the same frozen network. This alternative sees raw input coordinates
    # and a numerical response as well. No clause trace, gate, size or logic operator enters it.
    vg,m=fit_local_response_sae(x[tr],h[tr],y[tr],seed=seed,width=4*d)
    models['local_response']=vg;info['local_response']=m
    vr,mr=fit_local_response_sae(x[tr],h[tr],np.random.default_rng(seed+1463).permutation(y[tr]),seed=seed,width=4*d)
    models['local_response_shuffled']=vr
    # Residual directions may be chosen by W after selected hidden detectors have been fixed.
    vr,_,msg=complete_certificate_basis(vg,list(range(len(m['detectors']))),h[tr],h[va],w,seed=seed)
    models['local_response_short_c']=vr
    cross,mc=fit_local_response_sae(x[tr],h[tr],y[tr],seed=seed,width=4*d,strategy='crossfit')
    models['crossfit_response']=cross
    cshort,_,_=complete_certificate_basis(cross,list(range(len(mc['detectors']))),h[tr],h[va],w,seed=seed)
    models['crossfit_short_c']=cshort
    rows={}
    for name,model in models.items():
        z=matched_sae_codes(h,model,d)
        features=_single_feature_matching(z,truth,tr,te)
        rec=z@model['P'].T+model['d'];decide=_single_decision(w)
        original=decide(h@w['W2'].T+w['b2'])
        flips=int(np.sum(original!=decide(rec@w['W2'].T+w['b2'])))
        assert flips==0
        packet,diag=_single_native_packet(model,h[tr],h[va],w)
        scales=np.std(h[tr]@w['W2'].T+w['b2'],axis=0);scales=np.where(scales>1e-12,scales,1)
        cube=_matrix_eval(h,model,w['W2'],w['b2'],d,scales,max(np.sqrt(h[tr].var(axis=0).mean()),1e-12),decide,[packet],.25)[0]
        cost=int(cube['bits'])
        fallback=False
        if not cube['passed']:
            # An exact-row float32 packet is the fixed fallback. Do not choose alternative
            # sparse fits with the test examples. Record original calibration-selected failure.
            coef=w['W2']@model['P'];bias=w['W2']@model['d']+w['b2']
            fallback_packet=_native_full_readout_packet(coef,bias)
            cube=_matrix_eval(h,model,w['W2'],w['b2'],d,scales,max(np.sqrt(h[tr].var(axis=0).mean()),1e-12),decide,[fallback_packet],.25)[0]
            fallback=True
        rows[name]=dict(clause_r=features['alignment'],binary_balanced=features['balanced_accuracy'],
            exact_detectors=features['threshold_exact'],clause_count=features['clauses'],full_decision_errors=flips,
            reconstruction_max_abs=float(np.max(abs(h-rec))),C_bits=int(cube['bits']),calibrated_C_bits=cost,
            cube_pass=bool(cube['passed']),fallback=fallback,features=features['details'])
        if name.startswith('local_response'):
            n=len(mr['detectors'] if name=='local_response_shuffled' else m['detectors'])
            named=_single_feature_matching(z[:,:n],truth,tr,te)
            rows[name]['predesignated_clause_r']=named['alignment']
        if name.startswith('crossfit'):
            named=_single_feature_matching(z[:,:len(mc['detectors'])],truth,tr,te)
            rows[name]['predesignated_clause_r']=named['alignment']
        if len(i):rows[name]['pair_test']=score_difference_sae(model,h[i],h[j],W=w['W2'],k=1)
    return dict(phase=case['phase'],family=case['family'],case=case['case'],seed=int(seed),
                paired_fit=len(a),paired_test=len(i),scores=rows,local_response=info['local_response'],crossfit_response=mc)


def _native_full_readout_packet(coef,bias):
    """Serialize an exact affine readout as the ordinary sparse-row binary32 packet."""
    coef=np.asarray(coef);encoded=[];bits=0
    for row,b in zip(coef,bias):
        ids=np.flatnonzero(row)
        packet,nb=rate_sae_encode_head(coef.shape[1],ids,row[ids],b)
        encoded.append(packet);bits+=nb
    return dict(bits=bits,coef=coef.astype(np.float32),bias=np.asarray(bias,np.float32),heads=encoded)


# %% General feature study / second
def _difference_followup(phase,family,index):
    seed=3700481+211*index+(1973 if family=='CNF' else 0)
    x,_,truth,y=_ext_logic_formula(family,index,seed)
    w,s,_,_=_tc_fit_network(1.5*x,y,seed+98217)
    if np.any(s['logits'].argmax(1)!=y):raise ArithmeticError('Teacher truth mismatch')
    h=s['h1'];d=h.shape[1];tr,va,te=np.split(np.random.default_rng(seed+17921).permutation(len(y)),[128,192])
    return _difference_followup_case(x,h,y,w,truth,tr,va,te,seed,phase,family,index)


def _difference_archived_second(case):
    return _difference_followup_case(*(case[k] for k in ('bits','h','out','w','truth','fit','val','test','seed','phase','family','case')))


def _difference_followup_case(x,h,y,w,truth,tr,va,te,seed,phase,family,index):
    d=h.shape[1]
    a,b=_difference_bit_pairs(x,tr,seed);ac,bc=_difference_bit_pairs(x,va,seed+1);i,j=_difference_bit_pairs(x,te,seed+2)
    models={'original':bipolar_sae_from_basis(np.eye(d),4*d,d)}
    models['centered']=fit_difference_sae(h[tr],h[a],h[b],w['W2'],seed=seed,method='identity')
    models['paired']=fit_difference_sae(h[tr],h[a],h[b],w['W2'],seed=seed)
    models['difference_ica']=fit_difference_sae(h[tr],h[a],h[b],w['W2'],seed=seed,method='difference_ica')
    named={};meta={}
    for name,fn in [('projection',fit_projection_response_sae),('regions',fit_regional_response_sae)]:
        for control in (False,True):
            m,details=fn(x[tr],h[tr],(np.random.default_rng(seed+731).permutation(y[tr]) if control else y[tr]),seed=seed,width=4*d)
            label=name+('_shuffled' if control else '')
            named[label]=len(details['detectors'])
            models[label]=m
            meta[label]=details
            if not control:
                compact,pkt,completion=complete_certificate_basis(m,list(range(named[label])),h[tr],h[va],w,seed=seed)
                models[label+'_short_c']=compact;named[label+'_short_c']=named[label]
    decide=_single_decision(w)
    rate,ratepacket,rateinfo=fit_edit_rate_sae(h[tr],h[a],h[b],h[va],h[ac],h[bc],w['W2'],w['b2'],decision=decide,seed=seed)
    models['edit_rate']=rate;meta['edit_rate']=rateinfo
    out={}
    scales=np.std(h[tr]@w['W2'].T,axis=0);scales=np.where(scales>1e-12,scales,1)
    for name,model in models.items():
        z=matched_sae_codes(h,model,d)
        fullerr=int(np.sum(decide((z@model['P'].T+model['d'])@w['W2'].T+w['b2'])!=y))
        if fullerr:raise ArithmeticError('The full SAE failed to preserve the decisions.')
        packet=ratepacket if name=='edit_rate' else _single_native_packet(model,h[tr],h[va],w)[0]
        cube=_matrix_eval(h,model,w['W2'],w['b2'],d,scales,max(np.sqrt(h[tr].var(axis=0).mean()),1e-12),decide,[packet],.25)[0]
        alignment=_single_feature_matching(z,truth,tr,te)
        out[name]=dict(clause_r=alignment['alignment'],full_clauses=alignment['clauses'],exact_detectors=alignment['threshold_exact'],
                       C_bits=cube['bits'],cube_pass=cube['passed'],cube_decision_errors=cube['disagreements'],cube_max_row_nrmse=cube['worst'],
                       full_decision_errors=fullerr,pair_test=score_difference_sae(model,h[i],h[j],w['W2'],k=1))
        out[name]['packet_pair_test']=score_edit_rate_sae(model,packet,h[i],h[j],w['W2'],bias=w['b2'],decision=decide,k=1)
        if name in named:
            out[name]['designated_r']=_single_feature_matching(z[:,:named[name]],truth,tr,te)['alignment']
            out[name]['n_designated']=named[name]
    return dict(phase=phase,family=family,case=index,seed=int(seed),scores=out,training=meta)


def _difference_followup_job(job):
    return _difference_followup(*job)


# %% General feature study / entry
def run_general_sae_study(out='General_SAE_results.zip',workers=1,archives=None):
    """Reproduce paired-edit and response-distillation evaluations. Optionally replay seven original teachers."""
    import tempfile,platform
    from importlib.metadata import version
    output=Path(out)
    if workers<1:raise ValueError('workers must be positive')
    if archives is not None and (len(archives)!=4 or any(not Path(f).is_file() or Path(f).resolve()==output.resolve() for f in archives)):
        raise ValueError('Supply all four existing project archives, or omit archives.')
    output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=output.parent,delete=False) as f:temporary=Path(f.name)
    try:
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as archive:
            def record(name,results):
                archive.writestr(name+'.json',json.dumps(results,default=serial,allow_nan=False))
            record('protocol',dict(unit='Independent teacher or data split; never average clause or digit intervention rows as if independently trained models.',
                primary='One measured pair replaces one signed coordinate. Its index minimizes the joint hidden and downstream residual with the donor value fixed. Full-fidelity and finite sparse native readouts separately audited.',
                splits='Logic teachers see all 256 assignments. Generic SAE fits on 128, calibrates on 64, audits semantic features on 64 distinct inputs. Input-bit pairs never cross partitions. Only the evaluator sees clauses.',
                selection='12 development, 48 new paired/conditional comparisons, 32 further fresh teachers for projection, region, and finite-cost selection. Seven original teachers are historical benchmarks.',
                representation='Signed affine coordinate pairs, 4d slots, Top-d, exact inverse before roundoff. Cost is conditional on supplied dictionary; learnable square affine change costs 2+32(d*d+d) bits at binary32 if separately sent. Synthetic signed readout and physical positive/negative slot codes are identified separately.',
                python=platform.python_version(),packages={p:version(p) for p in ('numpy','scipy','scikit-learn','joblib')}))
            for phase,n in [('development',6),('new',24)]:
                jobs=[(phase,f,k) for f in ('DNF','CNF') for k in range(n)]
                record(phase,_single_sae_jobs(_difference_logic_job,jobs,workers))
            if archives:
                originals=single_sae_archived_cases(*archives)
                record('archived',_single_sae_jobs(_difference_logic_case,originals,workers))
                record('archived_followup',_single_sae_jobs(_difference_archived_second,originals,workers))
            record('followup',_single_sae_jobs(_difference_followup_job,[('further',f,k) for f in ('DNF','CNF') for k in range(16)],workers))
            record('continuous',run_difference_continuous_study())
            record('digits',run_difference_digits_study())
            record('digits_transfer',run_difference_digits_transfer())
            record('continuous_response',run_general_view_controls())
            record('measured_response',run_difference_measured_study())
            record('rate_controls',run_difference_rate_study())
            record('rate_digits',run_difference_rate_digits_study())
            record('response_rate',run_response_rate_controls())
            record('projection_controls',run_general_projection_pilot(workers=workers))
            record('region_controls',run_regional_response_controls())
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


# %% General feature study / figures
def plot_general_sae_study(results,output):
    """Plot held-out semantic recovery and leave-one-operation-out edit fidelity."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.lines import Line2D
    with zipfile.ZipFile(results) as z:
        data=lambda name:json.loads(z.read(name+'.json'))
        follow=data('followup');transfer=data('digits_transfer')['cases']
    fig=Figure(figsize=(11,5.9),facecolor='white');FigureCanvasAgg(fig)
    blue='#00685e';purple='#824686';gray='#667984';navy='#182e3e'
    fig.text(.06,.93,'How feature recovery trades off against readout length',color=navy,weight='bold',fontsize=20)
    a,b=fig.subplots(1,2,gridspec_kw={'width_ratios':[1.18,1.]})
    fig.subplots_adjust(left=.083,right=.96,top=.76,bottom=.25,wspace=.53)
    for ax in [a,b]:
        for spine in ax.spines.values():spine.set_visible(False)
        ax.grid(axis='x',color='#dbe6e8');ax.set_axisbelow(True)
        ax.tick_params(length=0,labelcolor=navy,labelsize=10)
    a.set_title('Clause recovery and encoded C',loc='left',color=navy,weight='bold',fontsize=13,pad=15)
    methods=[('original','Original',gray,(0,-14)),('centered','Centered',gray,(-10,-14)),
        ('projection_short_c','Projection + short C',blue,(1,8)),('regions_short_c','Regions + short C',blue,(-35,8)),
        ('edit_rate','Edit criterion',purple,(-28,9))]
    common=[r for r in follow if all(r['scores'][key]['cube_pass'] for key,_,_,_ in methods)]
    for key,label,color,offset in methods:
        x=np.mean([r['scores'][key]['C_bits'] for r in common])/1000
        y=np.mean([r['scores'][key]['clause_r'] for r in common])
        a.scatter(x,y,color=color,s=68,zorder=4)
        a.annotate(label,(x,y),xytext=offset,textcoords='offset points',fontsize=9,color=color)
    a.set_xlabel('Mean bits per C matrix (thousands)',fontsize=10,color=navy)
    a.set_ylabel('Feature–clause correlation',fontsize=10,color=navy)
    a.set_xlim(.78,2.85);a.set_xticks([1,1.5,2,2.5]);a.set_ylim(.55,.88);a.set_yticks([.6,.7,.8])
    b.set_title('One-coordinate edit error on digits',loc='left',color=navy,weight='bold',fontsize=13,pad=15)
    # Purposeful transfer test uses the same images for each training regime.
    fig.canvas.draw()
    labels=['Horizontal shift','Vertical shift','Stroke width']
    kinds=['horizontal','vertical','stroke']
    for j,k in enumerate(kinds):
        vals=[np.mean([r['methods'][m]['per_test_operation'][k]['1']['joint_nrmse'] for r in transfer]) for m in ['sparse_changes_all','sparse_changes_omit_'+k]]
        b.plot(vals,[j,j],color='#b4c1c4',lw=2.5)
        for x,c in zip(vals,[blue,purple]):b.scatter(x,j,c=c,s=56,zorder=3)
    b.set_ylim(2.5,-.5);b.set_xlim(.65,.79);b.set_xticks([.65,.70,.75]);b.set_yticks(range(3),labels)
    hands=[Line2D([],[],ls='',marker='o',color=c,label=s) for c,s in [(blue,'Edit seen in training'),(purple,'Edit withheld')]]
    b.legend(handles=hands,frameon=False,loc='lower left',bbox_to_anchor=(-.19,-.31),ncol=2,fontsize=9,columnspacing=.8)
    fig.text(.06,.070,f'Left panel uses the {len(common)} further teachers for which all five displayed readouts passed the same full-cube fidelity test.',fontsize=9,color=gray)
    fig.text(.06,.031,'The right panel averages four digit classifiers on held-out images. Lower error means one changed coordinate explains more of the edit.',fontsize=9,color=gray)
    output=Path(output);output.parent.mkdir(exist_ok=True,parents=True);fig.savefig(output,dpi=165,facecolor='white');return output


# %% Stress tests / logic
def _hg_logic_formula(rng, raw_dim, terms, mixed):
    """Signed activation events; CNF uses their complement as the classifier output."""
    clauses=[]
    signed_hub=(0,int(rng.integers(2)))
    for j in range(terms):
        order=(4,5,6)[j%3] if mixed else 3
        while True:
            common=[signed_hub] if mixed and j%2==0 else []
            pool=np.array([i for i in range(raw_dim) if not common or i!=signed_hub[0]])
            literals=common+[(int(i),int(rng.integers(2))) for i in rng.choice(pool,order-len(common),replace=False)]
            clause=tuple(sorted(literals))
            if not any(set(old)<=set(clause) or set(clause)<=set(old) for old in clauses):
                clauses.append(clause)
                break
    return clauses


def _hg_logic_values(numbers,clauses):
    numbers=np.asarray(numbers,dtype=np.int64)
    columns=[]
    for clause in clauses:
        mask=sum(1<<j for j,_ in clause);target=sum(value<<j for j,value in clause)
        columns.append((numbers&mask)==target)
    return np.column_stack(columns)


def _hg_logic_challenge(rng,raw_dim,clauses,n_per_term=12):
    """Reserve disjoint pairs for which one bit controls the unique firing term."""
    a=[];b=[];tags=[];used=set()
    for j,clause in enumerate(clauses):
        mask=sum(1<<i for i,_ in clause);target=sum(value<<i for i,value in clause)
        found=0
        for _ in range(40):
            positive=(rng.integers(1<<raw_dim,size=128,dtype=np.int64)&~mask)|target
            flips=rng.choice([i for i,_ in clause],size=len(positive))
            negative=positive^(1<<flips)
            ok=(_hg_logic_values(positive,clauses).sum(1)==1)&(~_hg_logic_values(negative,clauses).any(1))
            for high,low in zip(positive[ok],negative[ok]):
                high,low=int(high),int(low)
                if high in used or low in used:continue
                used.update((high,low));a.append(high);b.append(low);tags.append(j)
                found+=1
                if found==n_per_term:break
            if found==n_per_term:break
        if found!=n_per_term:raise RuntimeError('Insufficient distinct decisiveness challenges.')
    return np.asarray(a),np.asarray(b),np.asarray(tags)


def _hg_logic_sample(rng,d,n,forbidden):
    if d<=16:
        universe=np.arange(1<<d,dtype=np.int64)
        return rng.choice(universe[~np.isin(universe,np.array(sorted(forbidden),dtype=np.int64))],size=n,replace=False)
    chosen=set(forbidden);available=[]
    while len(available)<n:
        for raw in rng.integers(1<<d,size=n-len(available)+128):
            value=int(raw)
            if value not in chosen:
                available.append(value);chosen.add(value)
                if len(available)==n:break
    return np.asarray(available)


def _hg_logic_pairs(rng,dim,forbidden,count=4096):
    """Uniform starting assignments and coordinates, disjoint from protected splits."""
    seen=set(forbidden);positive=[];negative=[]
    while len(positive)<count:
        origins=rng.integers(1<<dim,size=2048)
        neighbors=origins^(1<<rng.integers(dim,size=len(origins)))
        for a,b in zip(origins,neighbors):
            a,b=int(a),int(b)
            if a in seen or b in seen:continue
            seen.update((a,b));positive.append(a);negative.append(b)
            if len(positive)==count:break
    return np.asarray(positive),np.asarray(negative)


def _hg_logic_statistics(labels,actual):
    labels=np.asarray(labels,bool);actual=np.asarray(actual,bool)
    sensitivity=float(actual[labels].mean()) if labels.any() else None
    specificity=float((~actual[~labels]).mean()) if (~labels).any() else None
    return dict(agreement=float(np.mean(actual==labels)),positive_recall=sensitivity,negative_recall=specificity,
                balanced_accuracy=(sensitivity+specificity)/2 if None not in (sensitivity,specificity) else None)


def _hg_logic_score(p,packet,meta,h,truth,tr,cal,te,cpos,cneg,labels,pred,W,b,decide):
    from scipy.optimize import linear_sum_assignment
    width=h.shape[1]
    z=matched_sae_codes(h,p,width)
    full=decide((z@p['P'].T+p['d'])@W.T+b)
    coded=apply_rate_sae_readout(p,h,packet['heads'],topk=width)
    decoded=decide(coded);native=h@W.T+b
    scales=native[tr].std(0);scales=np.where(scales>1.e-12,scales,1.)
    def measure(ix):
        disagreement=int(np.sum(decoded[ix]!=pred[ix]))
        worst=float(np.max(np.sqrt(np.mean((coded[ix]-native[ix])**2,axis=0))/scales))
        return dict(n=int(len(ix)),flips=disagreement,agreement=1-disagreement/len(ix),worst_row_nrmse=worst,
                    pass_fidelity=bool(disagreement==0 and worst<=.25+1.e-12))
    def match(indices):
        # Lock assignment/sign using only the SAE calibration points. All methods get identical rows.
        v=z[:,indices]
        def norm(x):
            x=x-x.mean(0)
            return x/np.maximum(np.linalg.norm(x,axis=0),1.e-15)
        ca=norm(v[cal]).T@norm(truth[cal].astype(float));ts=norm(v[te]).T@norm(truth[te].astype(float))
        units,features=linear_sum_assignment(-np.abs(ca))
        out=np.zeros(truth.shape[1])
        out[features]=np.where(ca[units,features]>=0,1.,-1.)*ts[units,features]
        return out.tolist()
    all_r=match(np.arange(z.shape[1]));named_r=match(np.asarray(meta['named_ids'],int)) if meta is not None else None
    return dict(C_bits=int(packet['bits']),training_scales=scales.tolist(),ordinary=measure(te),
                rare_challenge=measure(np.r_[cpos,cneg]),calibration=measure(cal),
                recovered_teacher_flips=int(np.sum(full!=pred)),alignment=float(np.mean(all_r)),per_term_r=all_r,
                named_alignment=float(np.mean(named_r)) if named_r is not None else None,named_per_term_r=named_r,
                named_count=len(meta['named_ids']) if meta is not None else None,
                teacher_switch_pairs_correct=int(np.sum((pred[cpos]!=pred[cneg])&(decoded[cpos]==pred[cpos])&(decoded[cneg]==pred[cneg]))),
                teacher_switch_pairs=int(np.sum(pred[cpos]!=pred[cneg])))


@_hard_prefix_codec_worker
def _hg_logic_job(job):
    import warnings
    from sklearn.neural_network import MLPClassifier
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits
    config,rawdim,hdim,wdim,terms,mixed,repeat=job[:7]
    control=job[7] if len(job)>7 else None
    acquisition=len(job)>8 and job[8]=='acquisition'
    seed=909211+10007*config+211*repeat+(700001 if control else 0)+(1100003 if acquisition else 0)
    rng=np.random.default_rng(seed)
    family='DNF' if repeat%2==0 else 'CNF'
    clauses=_hg_logic_formula(rng,rawdim,terms,mixed)
    high,low,tags=_hg_logic_challenge(rng,rawdim,clauses)
    nteach={12:1600,16:4096,24:6144}[rawdim]
    ntest=1024 if rawdim==12 else 2048
    nfit,ncal=640,256
    ids=_hg_logic_sample(rng,rawdim,nteach+nfit+ncal+ntest,set(np.r_[high,low].tolist()))
    if len(np.unique(np.r_[ids,high,low]))!=len(ids)+2*len(high):raise AssertionError('Split overlap.')
    num=np.r_[ids,high,low]
    nbase=len(num)
    if acquisition:
        lo,hi=_hg_logic_pairs(np.random.default_rng(seed+3161),rawdim,set(num))
        alo,ahi=np.split(np.arange(nbase,nbase+2*len(lo)),2)
        num=np.r_[num,lo,hi]
        if len(np.unique(num))!=len(num):raise AssertionError('Acquisition sample overlap.')
    x=((num[:,None]>>np.arange(rawdim))&1).astype(float)
    truth=_hg_logic_values(num,clauses)
    y=truth.any(1).astype(int)
    if family=='CNF':y=1-y
    ti,fit,cal,te,cp,cn=np.split(np.arange(nbase),np.cumsum([nteach,nfit,ncal,ntest,len(high)]))
    if control=='known_linear':
        # By construction all term functions are EXACT affine projections of this h.
        # Oracle labels are used to construct only this experimental control.
        rr=np.random.default_rng(seed+8913)
        extra=rr.permutation(rawdim)[:hdim-terms]
        factors=np.column_stack((truth,x[:,extra])).astype(float)
        q=np.linalg.qr(rr.normal(size=(hdim,hdim)))[0]
        shift=np.full(hdim,np.sqrt(hdim)+.2)
        h=factors@q+shift
        linear=rr.normal(size=(wdim,hdim))*.25
        vote=rr.normal(size=wdim);vote/=np.linalg.norm(vote)
        count=np.r_[np.ones(terms),np.zeros(hdim-terms)]
        linear+=vote[:,None]*(count-vote@linear)[None,:]
        off=np.abs(linear).sum(1)+1.
        W=linear@q;b=off-shift@W.T
        def decision(u):
            event=((np.maximum(u,0.)-off)@vote>.5).astype(int)
            return event if family=='DNF' else 1-event
        pred=decision(h@W.T+b)
        if not np.array_equal(y,pred) or not np.allclose((h-shift)@q.T,factors):
            raise ArithmeticError('Known hidden-factor or teacher construction failed.')
        nit=0;warning=False
    else:
        clf=MLPClassifier(hidden_layer_sizes=(hdim,wdim),activation='relu',solver='lbfgs',max_iter=160,
                          alpha=.01,random_state=seed+1,tol=1.e-6)
        with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            clf.fit(x[ti],y[ti])
        A,B,C=clf.coefs_;a,b,c=clf.intercepts_
        h=np.maximum(x@A+a,0.);W=B.T
        def decision(u):return (np.maximum(u,0.)@C+c>=0.).astype(int).ravel()
        pred=decision(h@W.T+b)
        if not np.array_equal(pred,clf.predict(x)):raise RuntimeError('Exported teacher disagrees with sklearn.')
        nit=int(clf.n_iter_);warning=bool(caught)
    teacher=dict(train=_hg_logic_statistics(y[ti],pred[ti]),test=_hg_logic_statistics(y[te],pred[te]),
                 positive_fraction=float(y[te].mean()),iterations=nit,convergence_warning=warning,
                 challenge=_hg_logic_statistics(y[np.r_[cp,cn]],pred[np.r_[cp,cn]]),
                 decisive_pair_truth_accuracy=float(((pred[cp]==y[cp])&(pred[cn]==y[cn])).mean()),
                 decisive_pair_truth_by_term=[float(((pred[cp[tags==k]]==y[cp[tags==k]])&(pred[cn[tags==k]]==y[cn[tags==k]])).mean()) for k in range(terms)])
    budgets={}
    policies={str(n):fit[:n] for n in ((640,) if control else (128,640))}
    if acquisition:
        crossed=np.flatnonzero(pred[alo]!=pred[ahi]);random=np.arange(160)
        if len(crossed)<160:raise RuntimeError('Insufficient teacher-decision changes in fixed query budget.')
        policies={'uniform':fit,'random_pairs':np.r_[fit[:320],alo[random],ahi[random]],
                  'boundary_pairs':np.r_[fit[:320],alo[crossed[:160]],ahi[crossed[:160]]]}
        teacher['acquisition_pairs_queried']=len(alo);teacher['acquisition_pairs_crossed']=len(crossed)
    for policy,tr in policies.items():
        original=bipolar_sae_from_basis(np.eye(hdim),4*hdim,hdim)
        centered={k:v.copy() for k,v in original.items()}
        center=h[tr].mean(axis=0)
        centered['e']=(-center@centered['D'].T).astype(np.float32);centered['d']=center.astype(np.float32)
        scores={}
        candidates=[('original',original),('centered',centered),('projection',None),('regions',None)]
        if control=='known_linear':
            # Audit-only dictionary: this rotation analytically unmixes all planted features.
            oracle=bipolar_sae_from_basis(q.T,4*hdim,hdim)
            oracle['e']=(-shift@oracle['D'].T).astype(np.float32)
            oracle['d']=shift.astype(np.float32)
            recovered=matched_sae_codes(h[te],oracle,hdim)[:,:terms]
            teacher['oracle_max_term_error']=float(np.abs(recovered-truth[te]).max())
            if teacher['oracle_max_term_error']>1.e-5:raise ArithmeticError('Oracle failed to decode terms.')
            candidates.append(('planted_oracle',oracle))
        for key,model in candidates:
            meta={'named_ids':list(range(terms))} if key=='planted_oracle' else None
            if model is None:
                model,pkt,meta=fit_response_rate_sae(x[tr],h[tr],pred[tr],h[cal],W,b,decision=decision,
                                                     method=key,width=4*hdim,seed=seed+19)
            else:
                _,pkt,_=train_native_rate_sae(h[tr],h[cal],W,b,start=model,topk=hdim,rounds=0,
                                              decision=decision,epsilon=.25,calibration_factor=.8)
            scores[key]=_hg_logic_score(model,pkt,meta,h,truth,tr,cal,te,cp,cn,y,pred,W,b,decision)
        budgets[policy]=dict(fit_events=truth[tr].sum(0).tolist(),scores=scores)
    if control:
        # An optimistic diagnostic: a supervised linear probe is allowed to see the
        # true clause labels, in contrast to every SAE. This is an existence test,
        # not an upper bound on every possible nonlinear hidden readout.
        A=np.column_stack((h[cal],np.ones(len(cal))));At=np.column_stack((h[te],np.ones(len(te))))
        coef=np.linalg.lstsq(A,truth[cal].astype(float),rcond=1.e-8)[0]
        estimate=At@coef;v=truth[te]-truth[te].mean(0);w=estimate-estimate.mean(0)
        correlation=(v*w).sum(0)/np.maximum(1.e-12,np.linalg.norm(v,axis=0)*np.linalg.norm(w,axis=0))
        teacher['supervised_probe_r']=correlation.tolist()
        teacher['exact_linear_factors']=bool(control=='known_linear')
    return dict(config=int(config),raw_dim=rawdim,hidden_dim=hdim,native_rows=wdim,term_count=terms,mixed_arity=mixed,
                seed=seed,family=family,repeat=repeat,teacher_train=0 if control=='known_linear' else nteach,calibration=ncal,test=ntest,
                teacher_type=control or 'trained',term_challenge_pairs=len(high),term_challenge_per_clause=12,formula=[[[int(i),int(s)] for i,s in t] for t in clauses],
                calibration_events=truth[cal].sum(0).tolist(),test_events=truth[te].sum(0).tolist(),teacher=teacher,budgets=budgets)


def run_hard_logic_study(workers=1,repeats=8):
    """Stress-test unchanged projection and region SAE fits against single, larger learned classifiers."""
    if repeats<1:raise ValueError('Use a positive number of teachers per condition.')
    conditions=[(12,16,8,6,False),(16,24,12,6,False),(16,24,12,12,True),(24,32,16,12,True)]
    jobs=[(i,*s,r) for i,s in enumerate(conditions) for r in range(repeats)]
    return dict(protocol=dict(conditional_cost='Transmitted positive/negative-slot C bits conditional on an existing dictionary; all d signed coordinates are available. Zero teacher class flips and maximum row NRMSE <=.25 required for strict eligibility.',
        truth='Uniform independent bits, genuinely trained two-hidden-layer ReLU classifier. Six common three-literal terms or twelve nonredundant overlapping terms of arities 4/5/6. Half the latter share a signed hub. Opposite outer classes encode DNF and CNF. Only the audit uses planted terms, and all teachers are retained.',
        assignments='Disjoint teacher training, nested 128/640 dictionary training, 256 calibration, and 1024 or 2048 independent natural audit assignments; reserve separately 12 unique single-bit decisive counterfactual pairs per clause. Calibration sets the sign and one-to-one assignment for held-out feature correlations. Missing rows in designated-unit matching receive zero.',
        tests='Teacher truth agreement and each class recall are separate from SAE fidelity to the frozen computation. A decisive pair is correct vs truth only if the frozen teacher gets both endpoints right.',
        projection_ceiling='The unchanged implementation searches at most eight raw projection components. Distinct designated correlation on twelve terms is therefore bounded above by 8/12.'),
        cases=_single_sae_jobs(_hg_logic_job,jobs,workers))


def run_hard_logic_oracle_study(workers=1,repeats=8):
    """On the same fresh twelve-term tasks compare trained h with a known invertible representation."""
    jobs=[(2,16,24,12,12,True,i,kind) for i in range(repeats) for kind in ('trained','known_linear')]
    return dict(protocol=dict(meaning='Eight fresh 16-bit tasks. The normal ReLU classifier is paired with a diagnostic teacher whose 24-dimensional hidden state is an invertible affine mixing of 12 exact planted term activations and 12 nuisance bits. Dense ReLU downstream rows realize the exact truth function. Both get identical fitting, calibration and test assignments.',
        fit='640 training examples, 256 calibration, 2048 natural held-out examples and 144 independent decisive pairs per task. A retrospective supervised OLS decoder is fit to calibration labels and tested separately. The added planted-oracle SAE uses the true inverse mixing only as a control. No clause labels enter either learned SAE.'),cases=_single_sae_jobs(_hg_logic_job,jobs,workers))


def run_hard_logic_acquisition_study(workers=1,repeats=8):
    """Hold training rows fixed at 640 and oversample generic single-coordinate decision changes."""
    jobs=[(2,16,24,12,12,True,i,kind,'acquisition') for i in range(repeats) for kind in ('trained','known_linear')]
    return dict(protocol=dict(meaning='Eight fresh paired 16-bit twelve-term problems. Compare uniform sampling against 320 uniform inputs plus 160 disjoint input pairs differing in a randomly chosen bit. Pair selection is either random or restricted to disagreement in the frozen teacher decision. Same 640 fitted rows per policy, same teacher, same untouched test.',
        inputs='Select the first 160 teacher-changing pairs among 4096 pairs with 8192 queried endpoints, plus 320 shared uniform labeled examples (8512 decision queries). The two other policies each need only 640 labels. Clause identity and labels are never used by either learned method. The known inverse and truth-supervised probe are separate controls.'),cases=_single_sae_jobs(_hg_logic_job,jobs,workers))


# %% Stress tests / continuous
def _hard_continuous_geometry(dimension, seed):
    """Generate a fixed invertible linear view and optional nuisance-dependent second chart."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, dimension, 121]))
    def orthogonal(d):
        q, r = np.linalg.qr(rng.normal(size=(d, d)))
        return q * np.sign(np.diag(r))
    mixture = orthogonal(dimension) @ np.diag(np.linspace(.75, 1.35, dimension)) @ orthogonal(dimension)
    other_chart = orthogonal(dimension - 1)
    rows = 8
    sparse = np.zeros((rows, dimension))
    for row in sparse:
        indices = rng.choice(dimension, 2, replace=False)
        row[indices] = rng.choice([-1., 1.], 2) * rng.uniform(.7, 1.3, 2)
    dense = rng.normal(size=(rows, dimension))
    banks = {'sparse': sparse, 'dense': dense}
    return mixture, other_chart, banks, rng.normal(size=rows)


def _hard_continuous_match(zcal, truthcal, ztest, truthtest):
    """Independent distinct signed matching, reported factor by factor."""
    from scipy.optimize import linear_sum_assignment
    def standardized(array):
        center = array - array.mean(0)
        return center / np.maximum(np.linalg.norm(center, axis=0), 1.e-12)
    cc = standardized(zcal).T @ standardized(truthcal)
    tt = standardized(ztest).T @ standardized(truthtest)
    units, factors = linear_sum_assignment(-np.abs(cc))
    scores = np.zeros(truthtest.shape[1])
    scores[factors] = np.sign(cc[units, factors]) * tt[units, factors]
    return scores


@_hard_prefix_codec_worker
def _hard_continuous_job(job):
    d, seed, condition, head = job
    mix, other, banks, bias = _hard_continuous_geometry(d, seed)
    W = np.linalg.solve(mix, banks[head].T).T
    chart = condition in ('context_shift', 'both_contexts')
    rare_start = 3 * d // 4

    def observe(factors):
        if not chart:
            return factors @ mix
        result = factors.copy()
        negative = result[:, 0] < 0
        result[negative, 1:] = result[negative, 1:] @ other
        return result @ mix

    def make_pairs(tag, count, regime, training=False):
        rng = np.random.default_rng(np.random.SeedSequence([seed, d, tag]))
        a = rng.normal(size=(count, d)); replacement = rng.normal(size=(count, d))
        if chart and training and condition == 'context_shift':
            a[:, 0] = np.abs(a[:, 0])
        choices = np.arange(int(chart), d)
        probabilities = np.ones(len(choices))
        if training and condition in ('rare_quarter', 'missing_quarter'):
            rare = choices >= rare_start
            probabilities[rare] = .004 * (~rare).sum() / max(1, rare.sum())
            if condition == 'missing_quarter':
                probabilities[rare] = 0.
        probabilities /= probabilities.sum()
        first = rng.choice(choices, count, p=probabilities)
        if regime == 'four':
            # Independent random four-coordinate intervention.
            ranks = rng.random((count, len(choices)))
            ids = choices[np.argsort(ranks, axis=1)[:, :4]]
        else:
            ids = first[:, None]
        b = a.copy()
        np.put_along_axis(b, ids, np.take_along_axis(replacement, ids, 1), 1)
        if training and condition == 'bad_pairs':
            bad = rng.random(count) < .75
            b[bad] = replacement[bad]
        return observe(a), observe(b), ids, a[:, 0] < 0

    rng = np.random.default_rng(np.random.SeedSequence([seed, d, 2105]))
    raw = rng.normal(size=(800 + 384 + 896, d))
    ftrain, fcal, ftest = np.split(raw, [800, 1184])
    train, cal, test = (observe(z) for z in (ftrain, fcal, ftest))
    train_count = 2 * d if condition == 'few_pairs' else 1024
    regime = 'four' if condition == 'multiple' else 'single'
    a, b, fit_ids, _ = make_pairs(617, train_count, regime, True)
    ca, cb, _, _ = make_pairs(621, 384, regime, True)
    ea, eb, ids, neg = make_pairs(627, 768, 'single')
    fa, fb, _, _ = make_pairs(631, 384, 'four')
    rare = ids[:, 0] >= rare_start
    _, packet, selection, candidates = _edit_rate_fit_all(
        train, a, b, cal, ca, cb, W, bias, None, seed, .02, .25)
    chosen = selection['selected_method']
    scales = np.asarray(selection['train_row_scales'])
    evaluated = {}
    for name in dict.fromkeys(['original', 'pca', 'difference_ica', 'readout', chosen]):
        model, encoded = candidates[name]
        qc = paired_feature_values(cal, model); qt = paired_feature_values(test, model)
        correlations = _hard_continuous_match(qc, fcal, qt, ftest)
        ordinary = _matrix_eval(test, model, W, bias, d, scales, selection['reconstruction_scale'],
                                None, [encoded], .25)[0]
        def edit(aa, bb, k):
            return score_edit_rate_sae(model, encoded, aa, bb, W, bias, None, k)['joint_nrmse']
        record = dict(bits=int(encoded['bits']), alignment=float(correlations.mean()),
                      rare_alignment=float(correlations[rare_start:].mean()),
                      common_alignment=float(correlations[:rare_start].mean()),
                      factors_over_90=int((correlations >= .9).sum()),
                      single_edit=edit(ea, eb, 1), rare_edit=edit(ea[rare], eb[rare], 1),
                      common_edit=edit(ea[~rare], eb[~rare], 1),
                      four_edit_one_coordinate=edit(fa, fb, 1), four_edit_four_coordinates=edit(fa, fb, 4),
                      ordinary_worst_row=ordinary['worst'], ordinary_pass=ordinary['passed'],
                      ordinary_reconstruction=ordinary['reconstruction'],
                      passing_rows=int((np.array(ordinary['row_nrmse']) <= .25).sum()))
        if chart:
            record['positive_context_edit'] = edit(ea[~neg], eb[~neg], 1)
            record['negative_context_edit'] = edit(ea[neg], eb[neg], 1)
            pc, pt = fcal[:, 0] >= 0, ftest[:, 0] >= 0
            record['positive_context_alignment'] = float(_hard_continuous_match(
                qc[pc], fcal[pc], qt[pt], ftest[pt]).mean())
            record['positive_to_negative_alignment'] = float(_hard_continuous_match(
                qc[pc], fcal[pc], qt[~pt], ftest[~pt]).mean())
        evaluated[name] = record
    return dict(dimension=d, seed=seed, condition=condition, head=head, selected=chosen,
                training_pairs=train_count, fit_rare_interventions=int((fit_ids >= rare_start).sum()),
                test_rare_interventions=int(rare.sum()), test_positive_context=int((~neg).sum()),
                dictionary_bits=2 if chosen=='original' else 2+32*(d*d+d),
                selection={name:{'bits': ds['bits'],'feasible':ds['feasible'],'joint_nrmse':ds['joint_nrmse']}
                           for name,ds in selection['candidates'].items()},
                selected_heads=[v.hex() for v in packet['heads']], test=evaluated)


def run_hard_continuous_study(workers=1, seeds=range(734941,734947)):
    """Audit unmodified finite-C paired SAE as dimension and intervention assumptions change."""
    seeds = list(seeds)
    conditions = ['clean','few_pairs','multiple','bad_pairs','rare_quarter','missing_quarter','context_shift','both_contexts']
    jobs = [(d, int(seed), setting, head) for d in (12,24,48) for seed in seeds
            for setting in (conditions if d == 24 else ['clean']) for head in ('sparse','dense')]
    rows = _single_sae_jobs(_hard_continuous_job, jobs, workers)
    return dict(protocol=dict(
        seeds=seeds, dimensions=[12,24,48], detailed_width=24, settings=conditions,
        splits={'ordinary_fit':800,'ordinary_calibration':384,'ordinary_test':896,
                'pairs_fit':1024,'pairs_fit_low_data':'2d','pairs_calibration':384,
                'test_single_pairs':768,'test_four_pairs':384},
        design='Same six mixing draws and independently generated test cases matched across the conditions and the two frozen heads at each dimension. There are eight numeric output rows using two or all factors in the reference chart. All output semantics independent of choosing the seven SAE candidates. Fit uses hidden states, unlabeled pairs and W. No planted factors or edit IDs enter fitting.',
        changes='Clean uses a random Gaussian coordinate resample. Multiple resamples four simultaneously. Bad pairs replace all variables for 75% of training and calibration donors. Rare gives the last quarter of coordinates a total edit probability near 0.4%. Missing omits that quarter from fitting and calibration edits. Ordinary activations and held-out test edits still cover them.',
        charts='The sign of latent coordinate zero selects one of two equally frequent dense rotations of the other coordinates. Both ordinary charts occur in fitting. The context coordinate itself is never edited. Context shift supplies pairs only in the positive chart; both-contexts supplies both. Sparse W is sparse in reference positive chart only. All unlabelled observation distributions are unchanged by switching charts.',
        metrics='One-to-one factor alignment is assigned on 384 separate ordinary calibration states and evaluated on 896 unseen states. Uniform/common/rare, positive/negative chart errors are one-coordinate normalized joint hidden and physical C replay errors. Four-coordinate errors use the public greedy donor patch. Costs are exact positive/negative-ReLU-slot codec bits conditional on D. Count embeddings and native data only once within a draw; experimental unit for uncertainty is the independent mix seed.'),
        cases=rows)


@_hard_prefix_codec_worker
def _hard_continuous_followup_job(job):
    """Diagnostic follow-ups fixed after the main sweep, on separate mixing seeds."""
    seed, intervention = job
    d = 48 if intervention == 'head_reuse' else 24
    rng = np.random.default_rng(np.random.SeedSequence([seed, d, 880]))
    mix, other_chart, banks, bias = _hard_continuous_geometry(d, seed)
    W = np.linalg.solve(mix, banks['sparse'].T).T
    cutoff = 3 * d // 4
    context = intervention == 'routed'
    def observe(z):
        if context:
            z = z.copy()
            negative = z[:, 0] < 0
            z[negative, 1:] = z[negative, 1:] @ other_chart
        return z @ mix
    def pair(count,indices):
        z = rng.normal(size=(count,d)); zp=z.copy()
        ids=rng.choice(indices,count)
        zp[np.arange(count),ids]=rng.normal(size=count)
        return observe(z),observe(zp),z[:,0]>=0,ids
    z, zcal, zte = (rng.normal(size=(n,d)) for n in (800,384,896))
    h, cal, hte = map(observe,(z,zcal,zte))
    base_ids=np.arange(1 if context else 0, cutoff if intervention=='coverage' else d)
    a,b,pc,_=pair(1024,base_ids); ca,cb,pcc,_=pair(384,base_ids)
    ta,tb,pt,ti=pair(768,np.arange(1 if context else 0,d))
    def report(model,packet,info,sub,ordinary_test):
        score=score_edit_rate_sae(model,packet,ta[sub],tb[sub],W,bias,None,1)
        audit=_matrix_eval(hte[ordinary_test],model,W,bias,d,np.asarray(info['train_row_scales']),
                           info['reconstruction_scale'],None,[packet],.25)[0]
        return dict(selected=info['selected_method'],bits=int(packet['bits']),error=score['joint_nrmse'],
                    ordinary_pass=bool(audit['passed']),ordinary_worst=float(audit['worst']))
    def fit(ordinary,paira,pairb,calibration,pa,pb):
        return fit_edit_rate_sae(ordinary,paira,pairb,calibration,pa,pb,W,bias,seed=seed)
    def dictionary_bits(info):
        return 2 if info['selected_method']=='original' else 2+32*(d*d+d)
    if intervention=='coverage':
        results={}
        for name,group in [('current',None),('extra_common',np.arange(cutoff)),
                           ('extra_uniform',np.arange(d)),('extra_rare',np.arange(cutoff,d))]:
            if group is None:
                aa,bb,cc,dd=a,b,ca,cb
            else:
                e0,e1,_,_=pair(48,group);v0,v1,_,_=pair(24,group)
                aa,bb=np.vstack((a,e0)),np.vstack((b,e1))
                cc,dd=np.vstack((ca,v0)),np.vstack((cb,v1))
            model,packet,info=fit(h,aa,bb,cal,cc,dd)
            row=report(model,packet,info,np.ones(len(ti),bool),np.ones(len(zte),bool))
            matched=_hard_continuous_match(paired_feature_values(cal,model),zcal,
                                            paired_feature_values(hte,model),zte)
            for label,mask in [('common',ti<cutoff),('rare',ti>=cutoff)]:
                row[label+'_error']=score_edit_rate_sae(model,packet,ta[mask],tb[mask],W,bias)['joint_nrmse']
            row['rare_alignment']=float(matched[cutoff:].mean())
            results[name]=row
        return dict(seed=seed,study=intervention,arms=results)
    if intervention=='routed':
        global_model,global_packet,global_info=fit(h,a,b,cal,ca,cb)
        joint=report(global_model,global_packet,global_info,np.ones(len(pt),bool),np.ones(len(zte),bool))
        joint['dictionary_bits']=dictionary_bits(global_info)
        local={}; target_energy=[]; squared=[]
        _,metric=_difference_weights(W,d)
        for name,sgn in [('positive',True),('negative',False)]:
            g=pc==sgn;v=pcc==sgn;t=pt==sgn;u=(z[:,0]>=0)==sgn
            uc=(zcal[:,0]>=0)==sgn;ut=(zte[:,0]>=0)==sgn
            model,packet,info=fit(h[u],a[g],b[g],cal[uc],ca[v],cb[v])
            row=report(model,packet,info,t,ut)
            row['dictionary_bits']=dictionary_bits(info)
            row['within_context_alignment']=float(_hard_continuous_match(
                paired_feature_values(cal[uc],model),zcal[uc],
                paired_feature_values(hte[ut],model),zte[ut]).mean())
            row['pairs_fit']=int(g.sum());row['pairs_test']=int(t.sum())
            local[name]=row
            energy=float(np.sum(((tb[t]-ta[t])@metric)**2))
            target_energy.append(energy);squared.append(energy*row['error']**2)
        return dict(seed=seed,study=intervention,global_frame=joint,local=local,
                    routed_error=float(np.sqrt(sum(squared)/sum(target_energy))),
                    routed_C_bits=sum(v['bits'] for v in local.values()),
                    routed_dictionary_bits=sum(v['dictionary_bits'] for v in local.values()))
    model,_,info=fit(h,a,b,cal,ca,cb)
    original=bipolar_sae_from_basis(np.eye(d),4*d,d)
    records={}
    for name in ('sparse','dense'):
        heads=[]
        for index in range(12):
            native=rng.normal(size=(8,d))
            if name=='sparse':
                native[:]=0
                for row in native:
                    idx=rng.choice(d,2,replace=False)
                    row[idx]=rng.uniform(.7,1.3,size=2)*rng.choice([-1.,1.],size=2)
            new_W=np.linalg.solve(mix,native.T).T;off=rng.normal(size=8)
            scale=np.std(h@new_W.T,axis=0);row={}
            for label,basis in [('learned',model),('original',original)]:
                _,msg,_=train_native_rate_sae(h,cal,new_W,off,start=basis,decision=None,topk=d,
                                              epsilon=.25,rounds=0)
                fit_guard=all(_matrix_eval(x,basis,new_W,off,d,scale,1.,None,[msg],.2)[0]['passed']
                              for x in (h,cal,np.vstack((a,b)),np.vstack((ca,cb))))
                if not fit_guard:
                    msg=_native_basis_packet(new_W@basis['P'],new_W@basis['d']+off,b'',0)
                diag=_matrix_eval(hte,basis,new_W,off,d,scale,1.,None,[msg],.25)[0]
                row[label]=dict(C_bits=int(msg['bits']),ordinary_pass=bool(diag['passed']),
                                worst_row_nrmse=float(diag['worst']),full_packet_fallback=not fit_guard)
            heads.append(row)
        orig=np.cumsum([r['original']['C_bits'] for r in heads])+2
        learned=np.cumsum([r['learned']['C_bits'] for r in heads])+dictionary_bits(info)
        winning=np.flatnonzero(learned<orig)
        records[name]=dict(heads=heads,total_after_12_original=int(orig[-1]),
                           total_after_12_learned=int(learned[-1]),
                           first_cheaper_head=int(winning[0]+1) if len(winning) else None)
    return dict(seed=seed,study=intervention,selected=info['selected_method'],
                dictionary_bits=dictionary_bits(info),families=records)


def run_hard_continuous_followups(workers=1,seeds=range(986209,986215)):
    """Post-sweep coverage, observed context routing, and unseen-readout amortization checks."""
    seeds=list(seeds)
    jobs=[(int(s),name) for name in ('coverage','routed','head_reuse') for s in seeds]
    return dict(protocol=dict(seeds=seeds,head='sparse reference head, eight output rows',
        coverage='d=24. 1024+384 common-only training and calibration edits. Extra conditions add exactly 48 train and 24 calibration edits. Their edited coordinate is selected among the common 18, all 24, or the six formerly absent coordinates. Intervening on named latent factors is an external data-collection capability. The SAE never gets their IDs.',
        routed='d=24. A single global dictionary and two local dictionaries use the same total ordinary rows and same paired observations in two charts. The local comparison is given the correct binary chart label both while fitting and during inference. The route selector is externally supplied. We report the sum of both C packets plus the separately stored cost of both dictionaries, excluding the cost of obtaining the label. Per-context factor matching is allowed separately and does not certify a shared semantic axis across charts.',
        head_reuse='d=48. Choose a dictionary once on a sparse eight-output matrix and ordinary/paired fitting data. Freeze that dictionary. Independently draw 12 sparse and 12 dense eight-row downstream matrices and price their actual serialized C packets. The selection matrix does not count toward the cumulative total. Charge original identity 2 bits, learned affine basis 2+32(d²+d) bits once. Each held-out row is audited on unseen ordinary inputs. Earlier returned wins, if any, are per independently generated sequence of task matrices; no task is extrapolated.'),
        cases=_single_sae_jobs(_hard_continuous_followup_job,jobs,workers))


# %% Stress tests / robust_pairs
@_hard_prefix_codec_worker
def _hard_direction_consensus_job(job):
    """Test an unlabelled line-consensus filter against ordinary and structured pair noise."""
    seed, decoy, jitter = job
    d = 24
    mix, _, banks, bias = _hard_continuous_geometry(d, seed)
    W = np.linalg.solve(mix, banks['dense'].T).T
    rng = np.random.default_rng(np.random.SeedSequence([seed, 194]))
    other, _ = np.linalg.qr(rng.normal(size=(d, d)))
    z, zcal, zte = (rng.normal(size=(n,d)) for n in (800,384,896))
    h, cal, hte = (v @ mix for v in (z,zcal,zte))
    def pairs(n, contaminated):
        z0 = rng.normal(size=(n,d))
        j = rng.integers(0,d,n)
        magnitude = rng.normal(size=n) - z0[np.arange(n),j]
        known = np.ones(n, dtype=bool) if not contaminated else rng.random(n) >= .75
        clean_axis = mix[j]
        unstructured = rng.normal(size=(n,d))
        alt_axis = unstructured if decoy == 'diffuse' else (other @ mix)[j]
        alt_axis *= np.linalg.norm(clean_axis,axis=1)[:,None] / np.linalg.norm(alt_axis,axis=1)[:,None]
        delta = np.where(known[:,None],clean_axis,alt_axis) * magnitude[:,None]
        a = z0 @ mix
        b = a + delta
        if contaminated:
            a += rng.normal(size=a.shape) * jitter/np.sqrt(d)
            b += rng.normal(size=b.shape) * jitter/np.sqrt(d)
        return a, b, known
    a,b,af = pairs(1024,True)
    va,vb,vf = pairs(384,True)
    ta,tb,_ = pairs(768,False)
    def normalize(x):
        return x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-15)
    diff=normalize(b-a)
    sims=np.abs(diff @ diff.T)
    np.fill_diagonal(sims,0)
    # Lock both thresholds in advance. Never compare a calibration pair to itself.
    keep=np.sum(sims>.95,axis=1)>=2
    vkeep=np.sum(np.abs(normalize(vb-va) @ diff.T)>.95,axis=1)>=2
    summary={}
    for key,mask,vmask in [('original',np.ones(len(af),bool),np.ones(len(vf),bool)),('line_filter',keep,vkeep)]:
        model,packet,info=fit_edit_rate_sae(h,a[mask],b[mask],cal,va[vmask],vb[vmask],W,bias,seed=seed)
        metrics=score_edit_rate_sae(model,packet,ta,tb,W,bias)
        native=_matrix_eval(hte,model,W,bias,d,info['train_row_scales'],info['reconstruction_scale'],None,[packet],.25)[0]
        semantic=_hard_continuous_match(paired_feature_values(cal,model),zcal,paired_feature_values(hte,model),zte)
        summary[key]=dict(semantic=float(np.mean(semantic)),clean_test_error=metrics['joint_nrmse'],bits=packet['bits'],
                          ordinary_pass=native['passed'],selected=info['selected_method'])
    return dict(seed=seed,decoy=decoy,jitter=jitter,results=summary,filter_precision=float(np.mean(af[keep])),
                filter_recall=float(np.sum(af[keep])/np.sum(af)),retained=int(np.sum(keep)))


def run_hard_direction_consensus(workers=1, seeds=range(660215,660221)):
    """Explicit followup: can repeated, unlabelled change directions rescue contamination?"""
    seeds=list(seeds)
    jobs=[(int(s),noise,jitter) for noise in ('diffuse','second_frame') for jitter in (0.,.1,.35) for s in seeds]
    return dict(protocol=dict(seeds=seeds,d=24,fit_pairs=1024,calibration_pairs=384,clean_test_pairs=768,
        contamination='.75 probability of a false donor. Their displacement norms match the genuine single-factor edits by construction. Diffuse false donors use a random direction per edit. Second-frame false donors use one of 24 fixed directions from another randomly rotated frame. Each training/calibration endpoint receives isotropic Gaussian jitter with total RMS 0, .1 or .35. The test endpoints are clean.',
        filter='Keep training pairs with absolute cosine above .95 to at least two other training differences, and calibration pairs supported at least twice in training. The filter uses no known factor, corruption label or W. Dense W and finite-C paired selection are held fixed for both arms. Independent mixes are matched across the contrasts.'),
        cases=_single_sae_jobs(_hard_direction_consensus_job,jobs,workers))


def plot_hard_direction_consensus(result, path):
    """Save paired-seed mean donor-copy error with bootstrap intervals over independent mixes."""
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(9406)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, protocol, label in zip(axes, ('diffuse', 'second_frame'),
                                        ('Diffuse false directions', 'Coherent second frame')):
        marker_styles = [('original', 'All pairs', '#365f85', 'o'),
                         ('line_filter', 'Direction filter', '#a4422e', 's')]
        for method, name, color, marker in marker_styles:
            values, lower, upper = [], [], []
            for noise in (0., .1, .35):
                runs = sorted((r for r in result['cases'] if r['decoy'] == protocol and r['jitter'] == noise),
                              key=lambda r: r['seed'])
                errors = np.array([r['results'][method]['clean_test_error'] for r in runs])
                means = rng.choice(errors, (10000, len(errors))).mean(axis=1)
                values.append(errors.mean())
                low, high = np.quantile(means, [.025, .975])
                lower.append(errors.mean()-low)
                upper.append(high-errors.mean())
            ax.errorbar((0., .1, .35), values, yerr=[lower, upper], label=name, color=color,
                        marker=marker, markersize=5, lw=1.6, capsize=3)
        ax.set_title(label, fontsize=12)
        ax.set_xticks((0., .1, .35), labels=('0', '.10', '.35'))
        ax.set_xlim(-.025, .375)
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=.22)
        ax.spines[['right','top']].set_visible(False)
        ax.set_xlabel('Training endpoint jitter (RMS)')
    axes[0].set_ylabel('Clean single-edit error (normalized RMS)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.52,.89), ncol=2, frameon=False)
    fig.suptitle('Recovering edits when 75% of donors are false', fontsize=15, y=.98)
    fig.text(.5,.025,'Means and 95% bootstrap intervals across six independent 24-dimensional mixtures.',
             ha='center',fontsize=9,color='#444444')
    fig.subplots_adjust(left=.10, right=.985, bottom=.18, top=.72, wspace=.13)
    fig.savefig(path, dpi=170, facecolor='white')
    plt.close(fig)


# %% Stress tests / selector
def _hard_selector_errors(model, packet, a, b, W):
    """Squared physical error of all one-slot copies, with the no-copy action in column d."""
    d = a.shape[1]
    axes = np.asarray(model['P'], dtype=float)[:, :d].T
    coefficients = np.asarray(packet['coef'], dtype=float)
    scales = np.linalg.norm(W, axis=1)
    active = scales > 0
    weights = np.zeros_like(scales)
    if np.any(active):
        weights[active] = np.sqrt(d / active.sum()) / scales[active]
    errors = np.empty((len(a), d + 1), dtype=float)
    for start in range(0, len(a), 96):
        sl = slice(start, start + 96)
        za = paired_feature_values(a[sl], model)
        zb = paired_feature_values(b[sl], model)
        dz = zb - za
        native = ((np.maximum(zb, 0) - np.maximum(za, 0))[:, :, None] * coefficients[:, :d].T
                  + (np.maximum(-zb, 0) - np.maximum(-za, 0))[:, :, None] * coefficients[:, d:2*d].T)
        delta = b[sl] - a[sl]
        target = np.column_stack((delta, (delta @ W.T) * weights))
        copy = np.concatenate((dz[:, :, None] * axes, native * weights), axis=2)
        residual = target[:, None, :] - copy
        errors[sl, :d] = np.einsum('ijk,ijk->ij', residual, residual)
        errors[sl, d] = np.einsum('ij,ij->i', target, target)
    return errors


@_hard_prefix_codec_worker
def _hard_cue_selector_case(job):
    d, seed = job
    mix, _, banks, bias = _hard_continuous_geometry(d, seed)
    W = np.linalg.solve(mix, banks['sparse'].T).T
    rng = np.random.default_rng(np.random.SeedSequence([seed, d, 2212]))
    ordinary = rng.normal(size=(2304, d))
    tr, vc, test = np.split(ordinary @ mix, [896, 1280])
    def pairs(n):
        x = rng.normal(size=(n, d))
        changed = rng.integers(d, size=n)
        y = x.copy()
        y[np.arange(n), changed] = rng.normal(size=n)
        return x @ mix, y @ mix, changed
    a, b, _ = pairs(1536)
    va, vb, _ = pairs(512)
    sa, sb, selector_ids = pairs(32*d)
    ta, tb, test_ids = pairs(3072)
    opaque = rng.permutation(d)
    def make_cues(ids):
        true = opaque[ids]
        noisy = true.copy()
        changed = rng.random(len(ids)) < .25
        noisy[changed] = (true[changed] + rng.integers(1, d, size=changed.sum())) % d
        return {'unique': (true, d), 'noisy25': (noisy, d), 'group4': (true // 4, d // 4),
                'shuffled': (rng.permutation(true), d)}
    training_cues = make_cues(selector_ids)
    test_cues = make_cues(test_ids)
    _, _, info, candidates = _edit_rate_fit_all(tr, a, b, vc, va, vb, W, bias, None, seed, .02, .25)
    rows = {}
    chosen = info['selected_method']
    for label, method in [('learned', chosen), ('original', 'original'), ('difference_ica', 'difference_ica')]:
        mdl, msg = candidates[method]
        calibration = _hard_selector_errors(mdl, msg, sa, sb, W)
        # Expose only the dictionary-calibration pairs and opaque cue labels while building policies.
        policies = {}
        for kind, (cues, n_cues) in training_cues.items():
            costs = np.zeros((n_cues, d + 1))
            np.add.at(costs, cues, calibration)
            policy = np.argmin(costs, axis=1)
            policy[np.bincount(cues, minlength=n_cues) == 0] = d
            policies[kind] = policy
        # Commit the action for each test cue before looking at either endpoint's encoding or native displacement.
        commitments = {kind: policy[test_cues[kind][0]] for kind, policy in policies.items()}
        audit = _hard_selector_errors(mdl, msg, ta, tb, W)
        energy = audit[:, d].sum()
        oracle = np.argmin(audit, axis=1)
        ix = np.arange(len(oracle))
        oracle_error = float(np.sqrt(audit[ix, oracle].sum() / energy))
        reference = score_edit_rate_sae(mdl, msg, ta[:96], tb[:96], W, bias)['joint_nrmse']
        check = float(np.sqrt(audit[:96].min(axis=1).sum() / audit[:96, d].sum()))
        if abs(reference - check) > 1.e-8:
            raise ArithmeticError('Per-action oracle disagrees with the existing finite packet scorer')
        policies_scored = {}
        for kind, action in commitments.items():
            error = float(np.sqrt(audit[ix, action].sum() / energy))
            policies_scored[kind] = dict(error=error, excess_over_oracle=error-oracle_error,
                chosen_oracle_fraction=float(np.mean(action == oracle)),
                selector_bits=int(len(policies[kind]) * int(np.ceil(np.log2(d + 1)))),
                actions=policies[kind].tolist())
        native = _matrix_eval(test, mdl, W, bias, d, info['train_row_scales'], info['reconstruction_scale'],
                              None, [msg], .25)[0]
        rows[label] = dict(method=method, C_bits=int(msg['bits']),
            D_bits=2 if method=='original' else 2+32*(d*d+d), ordinary_pass=native['passed'],
            ordinary_worst=native['worst'], oracle_error=oracle_error, oracle_verification_gap=abs(check-reference),
            policies=policies_scored)
    return dict(seed=seed, dimension=d, results=rows)


def run_hard_cue_selector_study(workers=1, seeds=range(712105, 712111)):
    """Blind learned dictionary followed by intervention-cue calibrated, prospectively committed copying."""
    seeds = list(seeds)
    jobs = [(d, int(seed)) for d in (24, 64) for seed in seeds]
    return dict(protocol=dict(seeds=seeds, dimensions=[24,64], ordinary=[896,384,1024],
        pairs={'dictionary_fit':1536, 'dictionary_validation':512, 'selector_calibration':'32*d', 'untouched_test':3072},
        geometry='Independent Gaussian factors, unknown invertible linear mixing, one factor resampled per pair, and an eight-row frozen W using two reference factors per row. W, hidden samples, and unlabelled pairs are available to the standard finite-C criterion. There is no planted factor or cue available during dictionary selection.',
        calibration='Fit one action per categorical cue using separate calibration donors: minimize total squared joint residual over all fixed signed-coordinate copies or no action. Clean cues are opaque IDs that perfectly specify the changed factor; noisy cues are independently replaced by a wrong ID with probability .25; grouped cues merge four random factors; shuffled cue sequences are independently permuted within calibration and test. The learned lookup sees cue labels, but no factor names. A categorical ID is available when committing the test action; donor measurement is required afterward to supply the value to copy. This is a conditional transfer test, not generation of an edit value.',
        metrics='Aggregate squared hidden plus normalized finite-C frozen-output displacement error, relative to no-op energy. The oracle may use both endpoints to select one of d edits or a no-op per pair. A separate implementation checks it against the existing scorer. Fidelity to W is tested on 1024 independent ordinary states. C uses the existing physical codec. D pays 2 bits for identity or two metadata bits and 32 bits per affine coefficient. Each lookup entry has ceil(log2(d+1)) bits; costs of acquiring or transmitting the incoming cues and donor values are excluded.'),
        cases=_single_sae_jobs(_hard_cue_selector_case, jobs, workers))


# %% Stress tests / vision
def _hard_digit_domains(images, labels, seed):
    """Test-only perturbations and a second domain from one embedded font."""
    from PIL import Image,ImageDraw,ImageFont
    from scipy.ndimage import rotate,shift
    rng=np.random.default_rng(seed)
    mild=[]; composed=[]
    for image in images:
        horizontal,tilt,vertical=rng.choice((-1,1),3)
        mild.append(shift(image,(0,.40*horizontal),order=1,mode='constant',prefilter=False))
        rotated=rotate(image,18*tilt,reshape=False,order=1,mode='constant',prefilter=False)
        composed.append(shift(rotated,(.75*vertical,.75*horizontal),order=1,mode='constant',prefilter=False))
    font=ImageFont.load_default(size=30)
    printed=[];glyph_labels=np.repeat(np.arange(10),40)
    for label in glyph_labels:
        im=Image.new('L',(48,48));draw=ImageDraw.Draw(im);char=str(label)
        bbox=draw.textbbox((0,0),char,font=font)
        draw.text((4-bbox[0],4-bbox[1]),char,fill=255,font=font)
        im=im.crop(im.getbbox())
        im=im.resize((int(rng.integers(19,29)),int(rng.integers(28,36))),Image.Resampling.LANCZOS)
        canvas=Image.new('L',(40,40));dx,dy=rng.integers(-3,4,size=2)
        canvas.paste(im,((40-im.width)//2+int(dx),(40-im.height)//2+int(dy)))
        canvas=canvas.rotate(float(rng.uniform(-10,10)),resample=Image.Resampling.BILINEAR)
        printed.append(np.asarray(canvas.resize((8,8),Image.Resampling.LANCZOS),float)/255.)
    return {'clean':(images,labels),'shift':(np.stack(mild),labels),
            'composition':(np.stack(composed),labels),'printed':(np.stack(printed),glyph_labels)}


def _hard_digit_descriptors(images):
    """Independent numerical audit. Includes position, mass, dispersion, tilt and edge energy."""
    total=images.sum((1,2));Y,X=np.mgrid[:8,:8]
    def weighted(v):
        return (images*v).sum((1,2))/np.maximum(total,1.e-12)
    cx,cy=weighted(X),weighted(Y)
    dx=X[None,:,:]-cx[:,None,None];dy=Y[None,:,:]-cy[:,None,None]
    sx,sy=np.sqrt(weighted(dx*dx)),np.sqrt(weighted(dy*dy))
    tilt=weighted(dx*dy)/np.maximum(sx*sy,1.e-8)
    edge=(np.abs(np.diff(images,axis=1)).sum((1,2))+np.abs(np.diff(images,axis=2)).sum((1,2)))/np.maximum(total,1.e-8)
    return np.column_stack((cx,cy,total,sx,sy,tilt,edge))


def _hard_digit_match(cal_codes,test_codes,cal_attr,test_attr,ycal,ytest,within=False):
    """Fix a distinct unit and a sign for each attribute using clean calibration images only."""
    from scipy.optimize import linear_sum_assignment
    def scale(a,labels):
        out=np.asarray(a,float).copy()
        if within:
            for label in np.unique(labels):
                ids=(labels==label)
                out[ids]-=out[ids].mean(0)
        out-=out.mean(0)
        return out/np.maximum(1.e-10,np.linalg.norm(out,axis=0))
    cal=scale(cal_codes,ycal).T@scale(cal_attr,ycal)
    test=scale(test_codes,ytest).T@scale(test_attr,ytest)
    units,attrs=linear_sum_assignment(-np.abs(cal))
    signed=np.zeros(cal.shape[1])
    signed[attrs]=np.sign(cal[units,attrs])*test[units,attrs]
    return dict(mean=float(signed.mean()),per_descriptor=signed.tolist())


def _hard_digit_raw_trace(flat,method,meta):
    if method=='projection':
        norm=(flat-np.asarray(meta['input_center']))/np.asarray(meta['input_scale'])
        ridges=norm@np.asarray(meta['encoder_weights'])+np.asarray(meta['encoder_bias'])
        all_components=np.logaddexp(0,5*ridges[:,meta['ridge_columns']])/5
    else:
        curves=[]
        for info in meta['regions']:
            ix=info['inputs']
            delta=(flat[:,ix]-info['center'])/info['bandwidth']
            curves.append(np.exp(-.5*(delta**2).sum(1)))
        all_components=np.column_stack(curves) if curves else np.zeros((len(flat),0))
    records=meta['detectors']
    return all_components[:,[row['component'] for row in records]]*np.array([row['orientation'] for row in records])


def _hard_digit_raw_alignment(target,positive):
    a=target-target.mean(0);b=positive-positive.mean(0)
    den=np.linalg.norm(a,axis=0)*np.linalg.norm(b,axis=0)
    vals=(a*b).sum(0)/np.maximum(1.e-10,den)
    return dict(mean=float(vals.mean()) if len(vals) else None,per_designated=vals.tolist(),
                n_constant=int((den<1.e-10).sum()))


def fit_support_guarded_response_sae(inputs,hidden,responses,hcal,W,bias=None,decision=None,width=None,seed=0,epsilon=.25):
    """Opt-in projection trainer that removes input coordinates constant on the inner fitting split.

    Re-expand ridge coefficients and group indices into the original input space for interpretation.
    The trained hidden-state SAE still consumes every hidden dimension. This rule addresses
    unidentifiable slopes on constant training coordinates, not extrapolation on varying axes.
    """
    x=np.asarray(inputs,dtype=float)
    if x.ndim!=2 or len(x)<24 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError('Provide at least 24 finite measurements of one or more raw coordinates.')
    tr=np.random.default_rng(seed).permutation(len(x))[:int(.75*len(x))]
    keep=np.flatnonzero(np.ptp(x[tr],axis=0)>0)
    reduced=x[:,keep] if len(keep) else np.zeros((len(x),1))
    model,packet,meta=fit_response_rate_sae(reduced,hidden,responses,hcal,W,bias=bias,
            decision=decision,method='projection',width=width,seed=seed,epsilon=epsilon)
    a=np.asarray(meta['encoder_weights'])
    weights=np.zeros((x.shape[1],a.shape[1]))
    if len(keep):
        weights[keep]=a
    meta['encoder_weights']=weights.tolist()
    meta['input_center']=x[tr].mean(0).tolist()
    scale=np.ones(x.shape[1])
    if len(keep):
        scale[keep]=meta['input_scale']
    meta['input_scale']=scale.tolist()
    for g in meta['groups']:
        g['inputs']=keep[g['inputs']].tolist() if len(keep) else []
    meta['support_guard']={'retained_inputs':keep.tolist(),'constant_inputs':np.setdiff1d(np.arange(x.shape[1]),keep).tolist()}
    return model,packet,meta


@_hard_prefix_codec_worker
def _hard_vision_case(job):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits
    import warnings
    seed,d=job[:2]
    guard_study=len(job)>2 and job[2]=='support_guard'
    if d not in (32,64):
        raise ValueError('The hard vision study supports widths 32 and 64.')
    data=load_digits()
    images=np.asarray(data.images,float)/16.; labels=data.target
    tr,rest=train_test_split(np.arange(len(labels)),train_size=.60,random_state=seed,stratify=labels)
    va,te=train_test_split(rest,test_size=.5,random_state=seed+1,stratify=labels[rest])
    flat=images.reshape(len(images),-1)
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',ConvergenceWarning)
        clf=MLPClassifier(hidden_layer_sizes=(96,d),activation='relu',solver='adam',alpha=.001,batch_size=96,max_iter=190,
                          random_state=seed+31*d).fit(flat[tr],labels[tr])
        def hidden(x):
            for A,b in zip(clf.coefs_[:2],clf.intercepts_[:2]):
                x=np.maximum(x@A+b,0)
            return x
        h=hidden(flat);W=clf.coefs_[2].T;b=clf.intercepts_[2]
        decision=lambda scores:scores.argmax(1)
        H,V=h[tr],h[va];scores=H@W.T+b
        scales=np.maximum(scores.std(0),1.e-10);rec_scale=max(float(np.sqrt(H.var(0).mean())),1.e-10)
        assert np.array_equal(decision(h@W.T+b),clf.predict(flat))
        terrains=_hard_digit_domains(images[te],labels[te],seed+349)
        packs={}
        for desc,(raw,y) in terrains.items():
            x=raw.reshape(len(raw),-1);u=hidden(x);ports=u@W.T+b
            packs[desc]=(x,y,u,_hard_digit_descriptors(raw),ports)
        caltraces=_hard_digit_descriptors(images[va]);methods={}
        method_names=['original','projection','guarded'] if guard_study else ['original','centered','activation_ica','projection','regions']
        for name in method_names:
            if name in ('projection','regions','guarded'):
                if name=='guarded':
                    model,packet,meta=fit_support_guarded_response_sae(flat[tr],H,scores,V,W,b,decision=decision,seed=seed,width=4*d)
                else:
                    model,packet,meta=fit_response_rate_sae(flat[tr],H,scores,V,W,b,decision=decision,method=name,seed=seed,width=4*d)
                named=meta['named_ids'];diag=meta['completion']['calibration']
                completion=meta['completion']['choice'];proposals=meta['completion']['proposals']
            else:
                if name=='original':
                    model=bipolar_sae_from_basis(np.eye(d),4*d,d)
                else:
                    model=fit_difference_sae(H,H,H,W=W,seed=seed,method='identity' if name=='centered' else 'activation_ica')
                _,packet,diag=train_native_rate_sae(H,V,W,b,start=model,decision=decision,epsilon=.25,calibration_factor=.8,topk=d,rounds=0)
                named=[];completion='fixed basis';proposals=1
            za=matched_sae_codes(V,model,d);zaval=za[:,:2*d]
            evaluations={}
            for desc,(x,y,u,attrs,ports) in packs.items():
                z=matched_sae_codes(u,model,d)
                packed=apply_rate_sae_readout(model,u,packet['heads'],topk=d)
                raw=z@model['P'].T+model['d']
                teacher_class=decision(ports)
                nr=np.sqrt(np.mean((packed-ports)**2,axis=0))/scales
                flips=int(np.sum(decision(packed)!=teacher_class))
                row=dict(count=len(u),flips=flips,worst_nrmse=float(nr.max()),row_nrmse=nr.tolist(),
                         passed=bool(flips==0 and nr.max()<=.25+1.e-12),
                         decoded_accuracy=float(np.mean(decision(packed)==y)),
                         full_nrmse=float(np.sqrt(np.mean((raw-u)**2))/rec_scale),
                         attributes=_hard_digit_match(zaval,z[:,:2*d],caltraces,attrs,labels[va],y),
                         within_digit_attributes=_hard_digit_match(zaval,z[:,:2*d],caltraces,attrs,labels[va],y,within=True))
                if name in ('projection','regions','guarded'):
                    pos=z[:,named]
                    row['named_attributes']=_hard_digit_match(za[:,named],pos,caltraces,attrs,labels[va],y)
                    row['within_digit_named_attributes']=_hard_digit_match(za[:,named],pos,caltraces,attrs,labels[va],y,within=True)
                    raw_method='projection' if name=='guarded' else name
                    row['own_input_function']=_hard_digit_raw_alignment(_hard_digit_raw_trace(x,raw_method,meta),pos)
                    if name=='projection':
                        constant=np.asarray(meta['input_scale'])<=1.00001e-8
                        supported=x.copy();supported[:,constant]=np.asarray(meta['input_center'])[constant]
                        off_support=np.any(np.abs(x[:,constant]-supported[:,constant])>1e-10,axis=1)
                        row['constant_fit_coordinates']=int(constant.sum())
                        row['fraction_activating_constant_fit_coordinate']=float(np.mean(off_support))
                        row['own_function_fixed_constant_coordinates']=_hard_digit_raw_alignment(_hard_digit_raw_trace(supported,name,meta),pos)
                    if name=='guarded':
                        row['constant_fit_coordinates']=len(meta['support_guard']['constant_inputs'])
                if desc in ('shift','composition'):
                    row['full_readout_one_edit']=score_difference_sae(model,h[te],u,W,k=1)['joint_nrmse']
                    # Score with the actual packet; materialization costs O(chunk_size*d*d).
                    row['packet_one_edit']=score_edit_rate_sae(model,packet,h[te],u,W,bias=b,decision=decision,k=1)['joint_nrmse']
                evaluations[desc]=row
            methods[name]=dict(bits=packet['bits'],n_named=len(named),completion=completion,n_completions=proposals,
                               feasible=diag['fit_and_validation_passed'],domains=evaluations)
        return dict(seed=seed,dimension=d,train_count=len(tr),calibration_count=len(va),test_indices=te.tolist(),
                    teacher_fit_accuracy=float(np.mean(decision(scores)==labels[tr])),iterations=int(clf.n_iter_),
                    active_hidden=int(np.sum(H.std(0)>1e-8)),methods=methods,
                    teacher_accuracy={key:float(np.mean(decision(v[4])==v[1])) for key,v in packs.items()})


def run_hard_vision_study(seeds=(13571,15493,17327,19697),dimensions=(32,64),workers=1):
    """Frozen numerical response discovery on larger real digit classifiers across domain shifts."""
    jobs=[(int(s),int(d)) for d in dimensions for s in seeds]
    cases=_single_sae_jobs(_hard_vision_case,jobs,workers)
    return dict(protocol=dict(seeds=list(seeds),dimensions=list(dimensions),
        images='1,797 8-by-8 measured handwritten digit images from scikit-learn load_digits. Stratified 60/20/20 source split per seed; repeated splits overlap and writer IDs are unavailable.',
        classifier='Two ReLU hidden layers (96, d) then ten linear logits. Classifier uses digit labels; response learners receive clean pixels, hidden states and frozen logits only.',
        dictionary='Unchanged public projection and regional response SAE with 4d slots, up to d active and native finite C selected with epsilon .25, zero class changes at fitting and calibration. Cost excludes dictionary. Baselines are unchanged original, centered and activation ICA.',
        domains='Test source image is clean, transformed by a signed .4-pixel horizontal shift, or transformed by a signed 18-degree rotation followed by .75-pixel horizontal and vertical shifts. Printed domain has 400 synthetic examples per split, 40 per class from one embedded Pillow Aileron font with size, offset and tilt jitter. No transformed domain or target descriptor is used to fit the SAE.',
        ground_truth='External seven numerical image descriptors: horizontal/vertical centroid, mass, horizontal/vertical spread, normalized tilt, normalized edge energy. Choose distinct ReLU units and signs using clean calibration; retain that match under each shift. Unmatched descriptors count zero. Within-digit metric centers each descriptor and unit by digit in each evaluation domain.',
        intrinsic='The own-input-function score is signed Pearson between each designated positive unit and its predeclared softplus ridge or Gaussian membership, with orientation fixed at fitting. It tests reproduction of the learned numerical description, not recovery of human concepts. Constant correlations count zero.',
        support_audit='Post-hoc diagnostic on projection input traces only: clamp inner-fit constant pixels (standard deviation at floor 1e-8) to their fitting means. Keep hidden features, class decisions, and packets untouched.',
        fidelity='Test for zero differences from teacher decisions and maximum native row NRMSE <=.25 in every domain, scaled to clean fit standard deviations. No test-time re-pruning, fallback, or retuning.',
        paired='For matched scan shifts use an oracle selection of one donor feature. Report mean normalized joint displacement residual separately for actual finite C and full exact readout.'),
        cases=cases)



def run_hard_vision_support_study(seeds=(13571,15493,17327,19697,24151,26317,28411,30271),dimensions=(32,64),workers=1):
    """Paired control for constant raw coordinates using discovery and additional split/initialization seeds."""
    jobs=[(int(s),int(d),'support_guard') for d in dimensions for s in seeds]
    cases=_single_sae_jobs(_hard_vision_case,jobs,workers)
    return dict(protocol=dict(seeds=list(seeds),dimensions=list(dimensions),
        original_seeds=[13571,15493,17327,19697],new_seeds=[24151,26317,28411,30271],
        comparison='For each frozen teacher, compare the original basis, unchanged projection learner, and opt-in projection refit after dropping strictly constant inner-fit raw coordinates. A separate post-hoc audit clamps those same unsupported pixels only in the original raw formula. Actual teacher inputs and hidden activations see the unmodified test pixels.',
        outcomes='Pre-specified for this follow-up: average correlation of raw formulas with designated hidden feature on clean, signed 0.4 pixel shift, rotation plus translation, and 400 printed digits per seed; independent shape descriptors; hard teacher-decision and row tolerance; finite C bits. Same split and domains as the larger vision benchmark. Additional seeds use the same data source and transformations.'),
        cases=cases)


# %% Stress tests / language
def _hard_lexicon():
    return ('NAME NUMBER STRING NEWLINE INDENT DEDENT OPEN_P CLOSE_P OPEN_B CLOSE_B OPEN_C CLOSE_C '
            'COMMA COLON DOT ASSIGN ARITH COMPARE AUGMENT OTHER_OP DEF CLASS IF ELSE FOR WHILE RETURN '
            'IN IS IMPORT FROM AS BOOL NONE TRY EXCEPT RAISE WITH LOGIC OTHER_KEY').split()


def _hard_syntax_file(path):
    import io,tokenize,token,keyword
    words=_hard_lexicon();idx={v:i for i,v in enumerate(words)}
    op={'(':'OPEN_P',')':'CLOSE_P','[':'OPEN_B',']':'CLOSE_B','{':'OPEN_C','}':'CLOSE_C',
        ',':'COMMA',':':'COLON','.':'DOT','=':'ASSIGN'}
    reserved={k:k.upper() for k in ('def','class','if','else','for','while','return','in','is','import','from','as','try','except','raise','with')}
    reserved.update({'elif':'ELSE','True':'BOOL','False':'BOOL','None':'NONE','and':'LOGIC','or':'LOGIC','not':'LOGIC'})
    history=[];attrs=[];depth=indent=0;line=[];stack=[]
    with tokenize.open(path) as handle:body=handle.read()
    for tok in tokenize.generate_tokens(io.StringIO(body).readline):
        t,v=tok.type,tok.string
        if t==token.NAME:typ=reserved.get(v,'OTHER_KEY' if keyword.iskeyword(v) else 'NAME')
        elif t==token.OP:typ=op.get(v,'COMPARE' if v in ('==','!=','>','<','>=','<=') else 'AUGMENT' if v.endswith('=') else 'ARITH' if v in ('+','-','*','**','/','//','%','&','|','^') else 'OTHER_OP')
        elif t in (token.NUMBER,token.STRING,token.NEWLINE,token.INDENT,token.DEDENT):typ=token.tok_name[t]
        else:continue
        prior=history[-1] if history else -1
        # Independent binary observations of the source prefix before predicting this token.
        attrs.append((indent>=2, bool(stack and stack[-1]=='('), bool(stack and stack[-1]=='['),len(stack)>=2,
                      not line, 'IMPORT' in line or 'FROM' in line, 'DEF' in line, prior==idx['NAME']))
        history.append(idx[typ])
        if typ in ('INDENT','DEDENT'):indent=max(0,indent+(1 if typ=='INDENT' else -1))
        elif typ=='NEWLINE':line=[]
        else:
            line.append(typ)
            if v in ('(','[','{'):stack.append(v)
            elif v in (')',']','}') and stack:stack.pop()
    tokens=np.asarray(history,np.uint8)
    if len(tokens)<25:return None
    windows=np.lib.stride_tricks.sliding_window_view(tokens,13)
    return windows[:,:12],windows[:,12],np.asarray(attrs,np.uint8)[12:]


def _hard_mark_training_clones(data,files):
    """Mark files whose complete normalized token stream occurs in teacher training."""
    if all('coarse_sha256' in item for item in files):
        seen={f['coarse_sha256'] for f in files if f['partition']=='train'}
        data['training_clone']=np.array([f['coarse_sha256'] in seen for f in files],bool)


def build_hard_token_corpus(seed=282091):
    """Sample coarse token classes from public Python stdlib and NumPy sources, split by source file."""
    import sysconfig,hashlib,tokenize,platform
    rng=np.random.default_rng(seed)
    libroot=Path(sysconfig.get_path('stdlib'));nproot=Path(np.__file__).parent
    # Avoid site-packages in the standard-library pool, mirrors, vendored tests, and fixtures.
    paths=list(libroot.glob('*.py'))
    for sub in sorted(libroot.iterdir()):
        if sub.is_dir() and sub.name not in ('site-packages','dist-packages','test','tests','__pycache__','ensurepip','idlelib','tkinter','lib2to3','turtledemo','venv','config'):
            paths.extend(p for p in sub.rglob('*.py') if not any(v in ('tests','test','__pycache__') for v in p.relative_to(sub).parts))
    domains=[('stdlib',libroot,paths,220),('numpy',nproot,[p for p in nproot.rglob('*.py') if not any(v in ('tests','test','testing','_vendor','vendored','distutils') for v in p.relative_to(nproot).parts)],100)]
    pool={q:[] for q in ('train','validation','calibration','test','numpy')};manifest=[];seen=set()
    for domain,root,files,cap in domains:
        base=sorted(set(files));chosen=[]
        for i in rng.permutation(len(base)):
            path=base[i]
            try:
                digest=hashlib.sha256(path.read_bytes()).hexdigest()
                if digest in seen:continue
                rows=_hard_syntax_file(path)
            except (OSError,ValueError,UnicodeError,tokenize.TokenError,SyntaxError):continue
            if rows is None or len(rows[1])<90:continue
            seen.add(digest);chosen.append((path,digest,rows))
            if len(chosen)>=cap:break
        if len(chosen)<20:raise ValueError('The local installation has too few source files. Load the saved corpus instead.')
        for j,(path,digest,(x,y,s)) in enumerate(chosen):
            frac=j/len(chosen);fold='numpy' if domain=='numpy' else 'train' if frac<.67 else 'validation' if frac<.77 else 'calibration' if frac<.87 else 'test'
            use=np.sort(rng.choice(len(y),min(430,len(y)),replace=False));fid=len(manifest)
            coarse_digest=hashlib.sha256(np.r_[x[0],y].tobytes()).hexdigest()
            manifest.append(dict(domain=domain,path=str(path.relative_to(root)),sha256=digest,coarse_sha256=coarse_digest,partition=fold,contexts=len(use)))
            pool[fold].append((x[use],y[use],s[use],np.full(len(use),fid,np.int32)))
    data={k+'_'+q:np.concatenate([r[j] for r in v]) for k,v in pool.items() for j,q in enumerate(('x','y','s','file'))}
    _hard_mark_training_clones(data,manifest)
    return data,dict(seed=seed,python=platform.python_version(),numpy=np.__version__,context=12,classes=_hard_lexicon(),
                     descriptors=['indent ≥ 2','inside parentheses','inside square brackets','nested brackets','start of logical line','import line','function signature line','previous token is NAME'],files=manifest)


def _hard_lm_forward(w,tokens):
    E=w['embedding'][tokens]+w['position'][None,:,:]
    q=E[:,-1]@w['query'];keys=E@w['key'];values=E@w['value'];scale=np.sqrt(q.shape[1])
    scores=np.einsum('nd,nld->nl',q,keys)/scale;scores-=scores.max(1,keepdims=True)
    attention=np.exp(scores);attention/=attention.sum(1,keepdims=True)
    mix=np.einsum('nl,nld->nd',attention,values)
    res=E[:,-1]+mix@w['attout']
    hidden=np.tanh(res@w['mlp']+w['hiddenbias'])
    return hidden@w['out']+w['outbias'],(E,q,keys,values,attention,mix,res,hidden)


def _hard_lm_grad(w,x,y):
    scores,(E,q,keys,values,att,mix,res,h)=_hard_lm_forward(w,x)
    scores-=scores.max(1,keepdims=True);err=np.exp(scores);err/=err.sum(1,keepdims=True)
    err[np.arange(len(y)),y]-=1.;err/=len(y)
    dh=(err@w['out'].T)*(1-h*h);dr=dh@w['mlp'].T;dm=dr@w['attout'].T
    da=np.einsum('nd,nld->nl',dm,values);ds=att*(da-(da*att).sum(1,keepdims=True))/np.sqrt(h.shape[1])
    dq=np.einsum('nl,nld->nd',ds,keys);dk=ds[:,:,None]*q[:,None,:];dv=att[:,:,None]*dm[:,None,:]
    de=dk@w['key'].T+dv@w['value'].T;de[:,-1]+=dr+dq@w['query'].T
    demb=np.zeros_like(w['embedding']);np.add.at(demb,x.ravel(),de.reshape(-1,de.shape[-1]))
    flat=E.reshape(-1,E.shape[-1])
    return dict(out=h.T@err,outbias=err.sum(0),mlp=res.T@dh,hiddenbias=dh.sum(0),attout=mix.T@dr,embedding=demb,
                position=de.sum(0),query=E[:,-1].T@dq,key=flat.T@dk.reshape(-1,dk.shape[-1]),value=flat.T@dv.reshape(-1,dv.shape[-1]))


def _hard_lm_metrics(logits,y):
    from scipy.special import logsumexp
    return dict(accuracy=float(np.mean(logits.argmax(1)==y)),nll=float(np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(y)),y])))


def _hard_train_lm(data,seed,d=48,steps=720):
    rng=np.random.default_rng(seed);xt,yt=data['train_x'],data['train_y'];V=len(_hard_lexicon());L=xt.shape[1]
    def arr(shape,sd):return (rng.normal(size=shape)*sd).astype(np.float32)
    w={name:arr((d,d),1/np.sqrt(d)) for name in ('query','key','value','attout','mlp')}
    w.update(embedding=arr((V,d),.14),position=arr((L,d),.09),out=arr((d,V),.15),hiddenbias=np.zeros(d,np.float32),outbias=np.zeros(V,np.float32))
    m={k:np.zeros_like(v) for k,v in w.items()};v2={k:np.zeros_like(v) for k,v in w.items()}
    val=rng.choice(len(data['validation_y']),min(1800,len(data['validation_y'])),replace=False)
    best=None;trace=[]
    for step in range(1,steps+1):
        ii=rng.integers(0,len(yt),size=96);g=_hard_lm_grad(w,xt[ii],yt[ii])
        lr=.003 if step<=steps*.75 else .0013
        for k in w:
            m[k]=.9*m[k]+.1*g[k];v2[k]=.999*v2[k]+.001*g[k]**2
            w[k]-=lr*(m[k]/(1.-.9**step))/(np.sqrt(v2[k]/(1.-.999**step))+1e-8)
        if step%120==0 or step==steps:
            logits,_=_hard_lm_forward(w,data['validation_x'][val])
            v=_hard_lm_metrics(logits,data['validation_y'][val]);trace.append(dict(step=step,**v))
            if best is None or v['nll']<best[0]:best=(v['nll'],{k:q.copy() for k,q in w.items()})
    return best[1],trace


def _hard_syn_align(code,concepts,cal_n):
    """One-to-one unit, polarity and matching chosen on calibration examples only."""
    from scipy.optimize import linear_sum_assignment
    def norm(a):
        a=a-a.mean(axis=0);return a/np.maximum(np.linalg.norm(a,axis=0),1.e-12)
    valid=np.flatnonzero((concepts[:cal_n].mean(0)>.01)&(concepts[:cal_n].mean(0)<.99))
    if not len(valid):return dict(r=None,count=0)
    if code.shape[1]==0:return dict(r=0.,count=len(valid))
    c=concepts[:,valid].astype(float);train=norm(code[:cal_n]).T@norm(c[:cal_n]);test=norm(code[cal_n:]).T@norm(c[cal_n:])
    i,j=linear_sum_assignment(-abs(train))
    return dict(r=float(np.sum(np.sign(train[i,j])*test[i,j])/len(valid)),count=len(valid),audit_ids=valid.tolist(),units=i.tolist(),assigned=valid[j].tolist())


@_hard_prefix_codec_worker
def _hard_language_case(data,seed=419023,width=48,steps=720):
    from threadpoolctl import threadpool_limits
    from time import perf_counter
    with threadpool_limits(1):
        started=perf_counter();w,trace=_hard_train_lm(data,seed,width,steps)
        rng=np.random.default_rng(seed+2109);groups={}
        class_n=len(_hard_lexicon())
        for split,n in [('train',1050),('calibration',750),('test',3200),('numpy',3200)]:
            ix=rng.choice(len(data[split+'_y']),min(n,len(data[split+'_y'])),replace=False)
            x=data[split+'_x'][ix];logits,cache=_hard_lm_forward(w,x)
            groups[split]=dict(x=x,h=cache[-1].astype(float),s=data[split+'_s'][ix],y=data[split+'_y'][ix],logits=logits,files=data[split+'_file'][ix])
        tr,cal=groups['train'],groups['calibration'];W=w['out'].T.astype(float);bias=w['outbias'].astype(float)
        decide=lambda p:p.argmax(1)
        base=bipolar_sae_from_basis(np.eye(width),4*width,width)
        models={};modelbits={}
        _,identity,diag=train_native_rate_sae(tr['h'],cal['h'],W,bias,start=base,decision=decide,topk=width,rounds=0)
        models['original']=(base,identity,None);modelbits['original']=2
        onehot=np.eye(class_n)
        for m in ('projection','rotated_input','shuffled_teacher'):
            enc=np.linalg.qr(rng.normal(size=onehot.shape))[0] if m=='rotated_input' else onehot
            if m=='rotated_input':rotated=enc.copy()
            raw=enc[tr['x']].reshape(len(tr['x']),-1)
            target=tr['logits'][rng.permutation(len(raw))] if m=='shuffled_teacher' else tr['logits']
            model,packet,meta=fit_response_rate_sae(raw,tr['h'],target,cal['h'],W,bias,decision=decide,seed=seed,method='projection')
            models[m]=(model,packet,meta['named_ids']);modelbits[m]=meta['affine_dictionary_bits']
        # Matched negative control in the rotated basis and an input-support repair in the original basis.
        raw=rotated[tr['x']].reshape(len(tr['x']),-1)
        mdl,pkt,meta=fit_response_rate_sae(raw,tr['h'],target,cal['h'],W,bias,decision=decide,seed=seed,method='projection')
        models['rotated_shuffled']=(mdl,pkt,meta['named_ids']);modelbits['rotated_shuffled']=meta['affine_dictionary_bits']
        mdl,pkt,meta=fit_support_guarded_response_sae(onehot[tr['x']].reshape(len(tr['x']),-1),tr['h'],tr['logits'],cal['h'],W,bias=bias,decision=decide,seed=seed)
        models['support_guard']=(mdl,pkt,meta['named_ids']);modelbits['support_guard']=meta['affine_dictionary_bits']
        # Stronger simple observational baselines: same code and readout tolerances.
        for m in ('pca','activation_ica','readout'):
            mdl=fit_difference_sae(tr['h'],tr['h'][:-1],tr['h'][1:],W,seed,m)
            _,packet,_=train_native_rate_sae(tr['h'],cal['h'],W,bias,start=mdl,decision=decide,topk=width,rounds=0)
            models[m]=(mdl,packet,None);modelbits[m]=2+32*(width**2+width)
        hist=np.ones((class_n,class_n));np.add.at(hist,(data['train_x'][:,-1],data['train_y']),1)
        results={};baseline={};teacher={}
        train_prefixes={row.tobytes() for row in data['train_x']}
        scales=np.std(tr['h']@W.T,0);scales=np.maximum(scales,1e-10)
        for split in ('test','numpy'):
            g=groups[split];h=g['h'];y=g['y'];ref=h@W.T+bias
            teacher[split]=dict(_hard_lm_metrics(ref,y),contexts=len(y),files=len(np.unique(g['files'])))
            novel=np.asarray([row.tobytes() not in train_prefixes for row in g['x']])
            if 'training_clone' in data:
                novel=novel & ~data['training_clone'][g['files']]
            teacher[split]['unseen_prefix']=dict(contexts=int(novel.sum()),**_hard_lm_metrics(ref[novel],y[novel])) if novel.any() else None
            baseline[split]=_hard_lm_metrics(np.log(hist[g['x'][:,-1]]),y)
            out={}
            for m,(mdl,packet,named) in models.items():
                joined=np.concatenate((cal['h'],h));z=matched_sae_codes(joined,mdl,width)
                s=np.concatenate((cal['s'],g['s']));key=len(cal['s']);zt=z[key:]
                actual=zt@packet['coef'].T+packet['bias'];decoded=zt@mdl['P'].T+mdl['d']
                row=np.sqrt(np.mean((actual-ref)**2,axis=0))/scales
                err=int(np.count_nonzero(actual.argmax(1)!=ref.argmax(1)))
                out[m]=dict(C_bits=int(packet['bits']),D_bits=modelbits[m],n_examples=len(y),decision_errors=err,worst_row=float(row.max()),
                        passed=bool(err==0 and row.max()<=.25),full_hidden_nrmse=float(np.linalg.norm(decoded-h)/np.linalg.norm(h-h.mean(0))),
                        task=_hard_lm_metrics(actual,y),matched=_hard_syn_align(z,s,key),
                        designated=_hard_syn_align(z[:,named],s,key) if named is not None else None,n_designated=len(named) if named is not None else None)
                if novel.any():
                    idx=np.r_[np.arange(key),key+np.flatnonzero(novel)]
                    out[m]['unseen_prefix']=dict(matched=_hard_syn_align(z[idx],s[idx],key),
                         designated=_hard_syn_align(z[idx][:,named],s[idx],key) if named is not None else None,
                         decision_errors=int(np.count_nonzero(actual[novel].argmax(1)!=ref[novel].argmax(1))),
                         contexts=int(novel.sum()))
            results[split]=out
        return dict(seed=seed,width=width,train_steps=steps,parameters=sum(a.size for a in w.values()),trace=trace,
                    seconds=perf_counter()-started,teacher=teacher,bigram=baseline,methods=results)


def run_hard_language_study(corpus,workers=1,seeds=(419023,431827,452053)):
    """Test unmodified generic dictionary learners in a trained single-head token-context model."""
    from joblib import Parallel,delayed,parallel_config
    with parallel_config(backend='loky',inner_max_num_threads=1):
        rows=Parallel(n_jobs=workers)(delayed(_hard_language_case)(corpus,int(s)) for s in seeds)
    return dict(protocol=dict(task='Predict the next coarse Python token class from 12 preceding coarse tokens.',
        teacher='One causal attention head at the final position, residual connection, tanh MLP, 48 hidden features, trainable embeddings and positions. Fully trained from random initialization. Independent seeds share the same source-file partition.',
        data='Data input tokens include indentation and delimiters. Semantic audit labels describe prefix state. Matched original and learned units compared on the same descriptors, assignment frozen on distinct calibration files. All natural tokens, strings, identifiers and numeric literals collapsed to broad categories.',
        shift='Train/early stop/calibrate/test partitions separated by whole Python standard-library source files. NumPy source files entirely unseen. The coarse next-token task is narrower than language modeling on text.',
        fit='The projection learner sees the clean teacher logits. A shared orthogonal recoding of the token alphabet changes axes and preserves all input information. The shuffled control permutes teacher logits. The support guard drops inner-fit constant input coordinates. The unseen_prefix subscore restricts to new 12-token prefixes and, with this archive, files whose complete normalized token stream is absent from training.'),cases=rows)


# %% Stress tests / suite
def _hard_load_token_corpus(corpus=None):
    """Build a source-file split corpus or restore the exact encoded dataset used in a result bundle."""
    import io,zipfile,json
    if corpus is None:
        return build_hard_token_corpus()
    path=Path(corpus)
    if path.suffix=='.npz':
        stream=path
        manifest=json.loads(path.with_name('corpus.json').read_text())
    else:
        with zipfile.ZipFile(path) as source:
            stream=io.BytesIO(source.read('token_corpus.npz'))
            manifest=json.loads(source.read('token_manifest.json'))
    with np.load(stream,allow_pickle=False) as encoded:
        data={key:encoded[key] for key in encoded.files}
    identifiers=set()
    for split in ('train','validation','calibration','test','numpy'):
        ids=set(data[split+'_file'].tolist())
        if identifiers.intersection(ids):
            raise ValueError('Source file overlap across corpus partitions')
        identifiers.update(ids)
        if any(manifest['files'][i]['partition']!=split for i in ids):
            raise ValueError('Manifest and token file assignments disagree')
    _hard_mark_training_clones(data,manifest['files'])
    return data,manifest


def run_hard_general_suite(out='Hard_general_SAE_results.zip',workers=1,corpus=None):
    """Run every hard benchmark, store per-fit measurements and the exact encoded corpus, and plot the results."""
    import json,io,zipfile,tempfile,os,platform,scipy,sklearn
    from threadpoolctl import threadpool_limits
    if workers<1:
        raise ValueError('workers must be positive')
    dest=Path(out).resolve()
    dest.parent.mkdir(parents=True,exist_ok=True)
    data,manifest=_hard_load_token_corpus(corpus)
    panels=(('logic',run_hard_logic_study),('logic_oracle',run_hard_logic_oracle_study),
            ('logic_acquisition',run_hard_logic_acquisition_study),('continuous',run_hard_continuous_study),
            ('continuous_followups',run_hard_continuous_followups),('pair_consensus',run_hard_direction_consensus),
            ('selector',run_hard_cue_selector_study),('vision',run_hard_vision_study),('vision_support',run_hard_vision_support_study))
    def encode(obj):
        return json.dumps(obj,default=serial,allow_nan=False,separators=(',',':'))
    with tempfile.NamedTemporaryFile(dir=dest.parent,suffix='.zip',delete=False) as temp:
        staging=Path(temp.name)
    try:
        with zipfile.ZipFile(staging,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z, threadpool_limits(1):
            for name,fn in panels:
                panel=fn(workers=workers)
                z.writestr(name+'.json',encode(panel))
                print(name,len(panel['cases']),'cases',flush=True)
            language=run_hard_language_study(data,workers=workers)
            z.writestr('language.json',encode(language))
            buf=io.BytesIO();np.savez_compressed(buf,**data)
            z.writestr('token_corpus.npz',buf.getvalue());z.writestr('token_manifest.json',encode(manifest))
            z.writestr('environment.json',encode(dict(python=platform.python_version(),numpy=np.__version__,
                scipy=scipy.__version__,sklearn=sklearn.__version__,precision='Stored C packet length in bits. Geometry payload is separate.',
                metric='Finite readout fidelity requires zero held-out decision changes if applicable and every row normalized RMS error <= 0.25.',
                replay='Run dnf_fi_astra_colab.py --hard-general-sae --corpus THIS_ZIP --out NEW_ZIP --workers N.')))
        os.replace(staging,dest)
    finally:
        if staging.exists():staging.unlink()
    figure=dest.with_name(dest.stem.removesuffix('_results')+'.png')
    plot_hard_general_study(dest,figure)
    return dict(results=str(dest),figure=str(figure))


# %% Stress tests / chart
def plot_hard_general_study(archive,path):
    """Plot held-out recovery, coverage and recoding effects from the per-fit records."""
    import zipfile,json,matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    with zipfile.ZipFile(archive) as z:
        def cases(name):
            return json.loads(z.read(name+'.json'))['cases']
        logic=cases('logic');support=cases('vision_support');coverage=cases('continuous_followups');language=cases('language')
    fig,axes=plt.subplots(2,2,figsize=(10.3,7.7))
    fig.patch.set_facecolor('#fbfaf7')
    cols=['#117a70','#97552a','#405d91','#6d4e81']
    def show(ax,groups,labels,ylim,title,unit,colors):
        ax.set_facecolor('#fbfaf7')
        for i,(values,color) in enumerate(zip(groups,colors)):
            x=i+np.linspace(-.09,.09,len(values))
            ax.scatter(x,values,color=color,alpha=.48,s=24,zorder=3,linewidths=0)
            ax.plot([i-.22,i+.22],[np.mean(values)]*2,color=color,lw=3,zorder=4)
        ax.set_xticks(range(len(labels)),labels,fontsize=9);ax.tick_params(axis='both',length=0,pad=5,labelcolor='#354650')
        ax.set_xlim(-.5,len(groups)-.5);ax.set_ylim(*ylim);ax.set_ylabel(unit,fontsize=9,color='#354650')
        ax.set_title(title,loc='left',fontweight='bold',fontsize=12.5,pad=9,color='#183948')
        for spine in ax.spines.values():spine.set_visible(False)
        ax.grid(axis='y',alpha=.2,zorder=0)
    def L(config,method):
        return [c['budgets']['640']['scores'][method]['named_alignment'] for c in logic if c['config']==config]
    show(axes[0,0],[L(1,'projection'),L(2,'projection'),L(1,'regions'),L(2,'regions')],['Proj.\n6 terms','Proj.\n12 terms','Regions\n6 terms','Regions\n12 terms'],(-.04,1.04),'A   Overlapping and rarer terms','Designated-unit correlation',[cols[0],cols[0],cols[1],cols[1]])
    cv=[r['arms'] for r in coverage if r['study']=='coverage']
    keys=list(cv[0]); show(axes[0,1],[[r[k]['rare_error'] for r in cv] for k in keys],['Initial','Extra\ncommon','Extra\nuniform','Extra\ntargeted'],(-.04,1.04),'B   Which additional pairs help?','Edit error on six missing factors',cols)
    v=[r for r in support if r['seed'] not in (13571,15493,17327,19697)]
    domains=list(v[0]['methods']['projection']['domains'])
    groups=[[r['methods'][m]['domains'][domains[d]]['own_input_function']['mean'] for r in v] for m,d in [('projection',0),('projection',1),('guarded',0),('guarded',1)]]
    show(axes[1,0],groups,['Original fit\nclean','Original fit\nshifted','Guarded fit\nclean','Guarded fit\nshifted'],(-.25,1.05),'C   A 0.4-pixel shift in digits','Feature vs. its own description, r',[cols[1],cols[1],cols[0],cols[0]])
    lk=['projection','rotated_input','rotated_shuffled','support_guard']
    show(axes[1,1],[[r['methods']['numpy'][k]['n_designated'] for r in language] for k in lk],['One-hot','Rotated\nalphabet','Rotated +\nshuffled logits','Guarded\none-hot'],(-.5,8.6),'D   Recoding identical token inputs','Number of designated features',cols)
    axes[1,1].set_yticks(range(0,9,2))
    fig.suptitle('When simple readouts lose their interpretation',x=.09,y=.975,ha='left',fontsize=20,fontweight='bold',color='#173747')
    fig.text(.09,.922,'Each dot is a fitted model or independent geometry. Horizontal bars show the mean.',fontsize=10,color='#43545b')
    fig.subplots_adjust(left=.09,right=.986,bottom=.10,top=.84,hspace=.72,wspace=.28)
    fig.savefig(path,dpi=170,facecolor=fig.get_facecolor(),bbox_inches='tight',pad_inches=.22)
    plt.close(fig)


# First-layer feature sparsity pilot. One Top-K SAE, with the first layer frozen.
def run_c_sparsity_trial(weights, Xtrain, Xtest, ytest, seed, *,
                         budgets=(1., .75, .5, .375, .25, .125),
                         width=24, topk=4, warm_steps=500, refit_steps=350,
                         initial_params=None):
    """Return held-out metrics and replayable parameters for a nested sparsity sweep.

    Inputs are row examples; W1,W2,W3 have shape (out,in). The same fit set,
    hyperparameters, and seed are shared across the paired arms. All training,
    mask choice, centering and scale estimation use Xtrain alone.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    x = np.asarray(Xtrain, np.float64)
    xt = np.asarray(Xtest, np.float64)
    yt = np.asarray(ytest).reshape(-1)
    w1, w2, w3 = (np.asarray(weights['W'+str(i)], np.float64) for i in (1,2,3))
    b1, b2, b3 = (np.asarray(weights['b'+str(i)], np.float64).reshape(-1) for i in (1,2,3))
    m, d = w1.shape
    if not (1 <= topk <= width and budgets[0] == 1.
            and all(0 < b <= a <= 1 for a,b in zip(budgets,budgets[1:]))):
        raise ValueError("Expected a valid Top-K and nonincreasing positive retention budgets starting at one.")
    center = x.mean(axis=0)
    eye = np.eye(d)

    def original_net(u):
        a = u @ w1.T + b1
        h = np.maximum(a, 0.) @ w2.T + b2
        return a, h, np.maximum(h, 0.) @ w3.T + b3

    def from_pre(a):
        h = np.maximum(a, 0.) @ w2.T + b2
        return np.maximum(h, 0.) @ w3.T + b3

    def encode(u, p):
        v = (u-center) @ p['E'] + p['e']
        h = np.maximum(v, 0.)
        ids = np.argpartition(-h, topk-1, axis=1)[:, :topk]
        z = np.zeros_like(h)
        np.put_along_axis(z, ids, np.take_along_axis(h, ids, axis=1), axis=1)
        return z

    true_a, _, true_logits = original_net(x)
    xa_scale = max(np.var(x,axis=0).mean(), 1.e-12)
    a_scale = max(np.var(true_a,axis=0).mean(), 1.e-12)
    log_scale = max(np.var(true_logits,axis=0).mean(), 1.e-12)
    # Equal directions initially, then independent encoder and decoder parameters.
    dirs = rng.normal(size=(d,width))
    dirs /= np.linalg.norm(dirs,axis=0,keepdims=True)
    params = dict(E=dirs.copy(),e=np.full(width, .2*np.sqrt(xa_scale)),
                  D=dirs.copy(),v=center.copy())

    def null_projectors(mask):
        proj = np.empty((width,d,d))
        for k in range(width):
            rows = w1[~mask[:,k]]
            if len(rows)==0:
                proj[k]=eye
            else:
                _, sv, vh = np.linalg.svd(rows,full_matrices=True)
                rank = int(np.sum(sv>max(1.e-13,sv[0]*1.e-10)))
                ns=vh[rank:]
                proj[k]=ns.T@ns
        return proj

    def project(M, proj):
        return np.einsum('kij,jk->ik', proj, M)

    def fit(base, mask, steps, output_aware, step_rng):
        p = {key:val.copy() for key,val in base.items()}
        proj = null_projectors(mask)
        p['D'] = project(p['D'],proj)
        # A known exact minimum has zero gradient. Do not let floating-point
        # residuals move it during checkpoint-matched optimization.
        if initial_params is not None:
            fit_recon=encode(x,p)@p['D'].T+p['v']
            if np.max(np.abs(fit_recon-x))<1.e-12:
                return p
        mo={key:np.zeros_like(val) for key,val in p.items()}
        ve={key:np.zeros_like(val) for key,val in p.items()}
        batch=min(128,len(x))
        for t in range(1,steps+1):
            ids=step_rng.integers(len(x),size=batch)
            u=x[ids]
            z=encode(u,p)
            recon=z@p['D'].T+p['v']
            dr=(2./(batch*d*xa_scale))*(recon-u)
            if output_aware:
                a2,h2,l2=original_net(recon)
                dl=(2./(batch*w3.shape[0]*log_scale))*(l2-true_logits[ids])
                da=((dl@w3)*(h2>0))@w2*(a2>0)
                # Layer fidelity supplements final-logit and reconstruction fidelity.
                da+=(.25*2./(batch*m*a_scale))*(a2-true_a[ids])
                dr+=da@w1
            dz=(dr@p['D'])*(z>0)
            gr=dict(E=(u-center).T@dz, e=dz.sum(0),D=project(dr.T@z,proj),v=dr.sum(0))
            lr=.008*(.15+.85*(1+np.cos(np.pi*(t-1)/steps))/2.)
            for key in p:
                mo[key]=.9*mo[key]+.1*gr[key]
                ve[key]=.999*ve[key]+.001*gr[key]**2
                step=(mo[key]/(1.-.9**t))/(np.sqrt(ve[key]/(1.-.999**t))+1.e-8)
                if key=='D':
                    step=project(step,proj)
                p[key]-=lr*step
        p['D']=project(p['D'],proj)
        return p

    total=m*width
    full=np.ones((m,width),bool)
    if initial_params is None:
        conventional=fit(params,full,warm_steps,False,rng)
        dense=fit(conventional,full,warm_steps,True,rng)
    else:
        conventional={k:np.array(initial_params[k],dtype=float,copy=True) for k in params}
        if any(conventional[k].shape!=params[k].shape for k in params):
            raise ValueError("Supplied encoder/decoder shapes must match width and input dimension.")
        initial_recon=encode(x,conventional)@conventional['D'].T+conventional['v']
        if np.max(np.abs(initial_recon-x))>1.e-10:
            raise ValueError("initial_params is reserved for a known exact training-set reconstruction.")
        dense={k:v.copy() for k,v in conventional.items()}
    fixed_c=w1@dense['D']
    zd=encode(x,dense)
    zm=zd.mean(0)
    base_prebias=b1+w1@dense['v']
    def fixed_bias(c):
        # Preserve the calibration mean under a fixed readout intervention.
        return base_prebias+(fixed_c-c)@zm

    def frozenscore(mask,target):
        # Exact greedy backward removal by the new calibration logit error.
        mask=mask.copy()
        cur=zd@(fixed_c*mask).T+fixed_bias(fixed_c*mask)
        while int(mask.sum())>target:
            jj,kk=np.nonzero(mask)
            # Change in each candidate's downstream logits, with fixed mean compensation.
            delta=-(zd[:,kk]-zm[kk])*fixed_c[jj,kk]
            old_h2=np.maximum(cur,0.)@w2.T+b2
            dh=np.maximum(cur[:,jj]+delta,0.)-np.maximum(cur[:,jj],0.)
            new_h=old_h2[:,None,:]+dh[:,:,None]*w2[:,jj].T[None,:,:]
            new_l=np.maximum(new_h,0.)@w3.T+b3
            losses=np.mean((new_l-true_logits[:,None,:])**2,axis=(0,2))
            best=int(np.argmin(losses))
            mask[jj[best],kk[best]]=False
            cur[:,jj[best]]+=delta[:,best]
        return mask

    def jointmask(p, mask, target):
        # Sequentially remove the edge with the smallest estimated local damage
        # after projecting that feature's decoder column. Gauss-Newton scores
        # include input, first-layer, and final-output sensitivity.
        mask=mask.copy()
        z=encode(x,p)
        v=p['D'].copy()
        zz=np.mean(z*z,axis=0)
        recon=z@v.T+p['v']
        a,h,_=original_net(recon)
        g=np.einsum('om,nm,mj,nj,jd->nod',w3,h>0,w2,a>0,w1,optimize=True)
        G=np.einsum('nk,nod,noe->kde',z*z,g,g,optimize=True)/(len(x)*w3.shape[0]*log_scale)
        G+=zz[:,None,None]*(eye/(d*xa_scale)+.25*(w1.T@w1)/(m*a_scale))[None,:,:]
        P=null_projectors(mask)
        for _ in range(int(mask.sum())-target):
            q=np.einsum('kde,je->kjd',P,w1)
            qnorm=np.einsum('kjd,kjd->kj',q,q)
            scale=np.divide(np.einsum('kjd,dk->kj',q,v),qnorm,
                            out=np.zeros_like(qnorm),where=qnorm>1.e-20)
            delta=q*scale[:,:,None]
            loss=np.einsum('kjd,kde,kje->kj',delta,G,delta,optimize=True)
            loss[~mask.T]=np.inf
            # Keep at least one nonzero decoder direction for every feature.
            impossible=(np.trace(P,axis1=1,axis2=2)[:,None]<1.5)&(qnorm>1.e-18)
            loss[impossible]=np.inf
            k,j=np.unravel_index(np.argmin(loss),loss.shape)
            if not np.isfinite(loss[k,j]):
                raise ValueError("This budget would exhaust every remaining decoder nullspace.")
            v[:,k]-=delta[k,j]
            if qnorm[k,j]>1.e-20:
                P[k]-=np.outer(q[k,j],q[k,j])/qnorm[k,j]
            mask[j,k]=False
        return mask

    rows,matrices=[],[]
    ta,_,tl=original_net(xt)
    truth=np.argmax(tl,axis=1)
    def record(method,frac,p,c,mask,cb,tied):
        z=encode(xt,p)
        z_fit=encode(x,p)
        a=z@c.T+cb
        l=from_pre(a)
        pred=np.argmax(l,axis=1)
        xr=z@p['D'].T+p['v']
        used=np.any(z_fit>0,axis=0)
        nz=np.abs(c)>1.e-9*max(1.,np.max(np.abs(c)))
        # Single-edge ablations use raw uncentered coefficients and fixed bias:
        # the neuron receives none of the feature's contribution.
        tested=np.where(nz)
        flips=[]
        for j,k in zip(*tested):
            alt=a.copy()
            alt[:,j]-=z[:,k]*c[j,k]
            flips.append(float(np.mean(np.argmax(from_pre(alt),axis=1)!=pred)))
        norm=lambda q,r:float(np.mean((q-r)**2)/max(1.e-12,np.mean(np.var(r,axis=0))))
        rows.append(dict(seed=int(seed),method=method,keep_fraction=float(frac),width=int(width),
                         topk=int(topk),budget_nonzeros=int(mask.sum()),total_entries=int(total),
                         actual_nonzeros=int(nz.sum()),zeros=int(total-nz.sum()),tied=bool(tied),
                         max_forbidden_abs=float(np.max(np.abs(c[~mask]),initial=0.)),
                         active_features_fit=int(used.sum()),active_column_nonzeros=int(nz[:,used].sum()),
                         mean_active=float(np.mean(np.sum(z>0,axis=1))),
                         accuracy=float(np.mean(pred==yt)),teacher_accuracy=float(np.mean(truth==yt)),
                         agreement=float(np.mean(pred==truth)),flips=int(np.sum(pred!=truth)),
                         class_balanced_agreement=float(np.mean([np.mean(pred[truth==j]==j) for j in np.unique(truth)])),
                         logit_fvu=norm(l,tl),preactivation_fvu=norm(a,ta),reconstruction_fvu=norm(xr,xt),
                         max_single_ablation_flip_rate=max(flips,default=0.),
                         mean_single_ablation_flip_rate=float(np.mean(flips)) if flips else 0.,
                         critical_edge_count=int(np.sum(np.array(flips)>0)),
                         test_size=int(len(xt)),fit_size=int(len(x))))
        matrices.append(dict(method=method,keep_fraction=float(frac),C=c.tolist(),mask=mask.tolist(),
                             D=p['D'].tolist(),encoder=p['E'].tolist(),encoder_bias=p['e'].tolist(),
                             input_center=center.tolist(),decoder_bias=p['v'].tolist(),readout_bias=cb.tolist()))
    record('ordinary',1.,conventional,w1@conventional['D'],full,b1+w1@conventional['v'],True)
    record('dense',1.,dense,fixed_c,full,base_prebias,True)
    mrng=np.random.default_rng(seed+8729)
    rand_order=mrng.permutation(total)
    fmask=full.copy()
    jmask=full.copy()
    joint=dense
    dense_control=dense
    for frac in budgets[1:]:
        target=round(frac*total)
        fmask=frozenscore(fmask,target)
        c=fixed_c*fmask
        record('frozen',frac,dense,c,fmask,fixed_bias(c),False)
        rmask=np.zeros(total,bool)
        rmask[rand_order[:target]]=True
        rmask=rmask.reshape(m,width)
        c=fixed_c*rmask
        record('random',frac,dense,c,rmask,fixed_bias(c),False)
        jmask=jointmask(joint,jmask,target)
        c=fixed_c*jmask
        record('frozen_joint_mask',frac,dense,c,jmask,fixed_bias(c),False)
        stage_seed=int(rng.integers(2**31))
        dense_control=fit(dense_control,full,refit_steps,True,np.random.default_rng(stage_seed))
        record('dense_refit',frac,dense_control,w1@dense_control['D'],full,
               b1+w1@dense_control['v'],True)
        joint=fit(joint,jmask,refit_steps,True,np.random.default_rng(stage_seed))
        c=w1@joint['D']
        record('joint',frac,joint,c,jmask,b1+w1@joint['v'],True)
    return dict(seed=int(seed),rows=rows,matrices=matrices)

def exact_binary_input_sae(Xtrain):
    """An exact width-24 Top-4 dictionary on eight two-level inputs, independent of the teacher.

    Fixed consecutive groups contain 4, 2, 1 and 1 bits. A ReLU indicator fires for each
    local assignment. This is an initialization control with logical features supplied by
    construction. The encoder's centering and the low / high levels use fit inputs only.
    """
    import numpy as np
    from itertools import product
    x=np.asarray(Xtrain, dtype=float)
    if x.ndim != 2 or x.shape[1] != 8:
        raise ValueError('The exact pattern control expects eight binary input coordinates.')
    lo, hi = x.min(axis=0), x.max(axis=0)
    if np.any(hi==lo) or not np.all((x==lo)|(x==hi)):
        raise ValueError('Each input coordinate must attain exactly two levels in the fit set.')
    middle=(lo+hi)/2
    groups=((0,1,2,3),(4,5),(6,),(7,))
    E=np.zeros((8,24)); D=np.zeros((8,24)); e=np.empty(24)
    center=x.mean(axis=0)
    k=0
    for group in groups:
        ids=np.asarray(group)
        for pattern in product((0.,1.),repeat=len(ids)):
            target=np.asarray(pattern)
            E[ids,k]=(2*target-1)/(hi[ids]-lo[ids])
            # Dot product plus intercept equals 1 minus the Hamming distance.
            e[k]=(center-lo)@E[:,k]+1-target.sum()
            D[ids,k]=lo[ids]+target*(hi[ids]-lo[ids])-middle[ids]
            k+=1
    return dict(E=E,e=e,D=D,v=middle)


# %% Frozen first-layer experiment: diagnostics and reproducible cross-fitting
def _c_audit_stage(weights, X, fit, test, clauses, stage, topk):
    """Score a fitted stage independently. Concept matches and deletion ranks use only fit rows."""
    arr = lambda name: np.asarray(stage[name], dtype=float)
    hidden = (X - arr('input_center')) @ arr('encoder') + arr('encoder_bias')
    positive = np.maximum(hidden, 0.)
    indices = np.argpartition(-positive, topk-1, axis=1)[:, :topk]
    code = np.zeros_like(positive)
    np.put_along_axis(code, indices, np.take_along_axis(positive, indices, axis=1), axis=1)
    W = weights['W1']
    C, D, mask = arr('C'), arr('D'), np.asarray(stage['mask'], bool)
    reconstruction = code @ D.T + arr('decoder_bias')
    preactivation = code @ C.T + arr('readout_bias')
    original_pre = X @ W.T + weights['b1']
    def logits(u):
        second_pre = np.maximum(u, 0.) @ weights['W2'].T + weights['b2']
        return np.maximum(second_pre, 0.) @ weights['W3'].T + weights['b3']
    baseline, prediction = logits(original_pre), logits(preactivation)
    ref_labels = baseline.argmax(-1)
    rec_scale = np.mean((X[test] - X[fit].mean(0)) ** 2)
    logit_scale = np.mean((baseline[test] - baseline[fit].mean(0)) ** 2)
    pre_scale = np.mean((original_pre[test] - original_pre[fit].mean(0)) ** 2)
    varying = np.ptp(code[fit], axis=0) > 1e-10
    fixed = C - W @ D
    if stage['method'] in ('joint','dense','ordinary','dense_refit') and np.abs(fixed).max() > 1e-7:
        raise AssertionError('Readout is inconsistent with the frozen layer and decoder.')
    if np.any(np.abs(C[~mask]) > 1e-7):
        raise AssertionError('A deleted edge exceeds the structural-zero tolerance.')
    edges = np.argwhere(mask & (np.abs(C) > 1e-10))
    scores_fit, scores_test, flip_counts = [], [], []
    for neuron, feature in edges:
        changed = preactivation.copy()
        changed[:,neuron] -= C[neuron,feature] * code[:,feature]
        changed_logit = logits(changed)
        scores_fit.append(np.mean((changed_logit[fit] - prediction[fit])**2))
        scores_test.append(np.mean((changed_logit[test] - prediction[test])**2))
        flip_counts.append(int((changed_logit[test].argmax(-1) != prediction[test].argmax(-1)).sum()))
    by_effect = np.argsort(-np.array(scores_fit),kind='stable')
    n_remove = max(1,int(np.ceil(.1*len(edges))))
    def remove_group(ids):
        masked = C.copy()
        e = edges[ids]
        masked[e[:,0], e[:,1]] = 0.
        after = logits(code[test] @ masked.T + arr('readout_bias')).argmax(-1)
        return dict(changed=int((after != prediction[test].argmax(-1)).sum()),
                    correct=int((after == ref_labels[test]).sum()))
    raw_bits = (X > .5).astype(float)
    clauses_truth = np.column_stack([dnf_y(raw_bits,[term]) for term in clauses])
    bits_match = _single_feature_matching(code, raw_bits, fit, test)
    clause_match = _single_feature_matching(code, clauses_truth, fit, test)
    return dict(test_n=len(test), teacher_agree_n=int((prediction[test].argmax(-1)==ref_labels[test]).sum()),
        input_r2=1-float(np.mean((reconstruction[test]-X[test])**2)/rec_scale),
        pre_r2=1-float(np.mean((preactivation[test]-original_pre[test])**2)/max(pre_scale,1e-20)),
        logit_nrmse=float(np.sqrt(np.mean((prediction[test]-baseline[test])**2)/max(logit_scale,1e-20))),
        mean_active=float((code[test]>0).sum(1).mean()),fit_varying=int(varying.sum()),
        mask_n=int(mask.sum()),raw_nnz=int((np.abs(C)>1e-10).sum()),C_size=int(C.size),
        max_abs_tie_error=float(np.abs(fixed).max()),
        varying_edge_count=int((mask[:,varying] & (np.abs(C[:,varying])>1e-10)).sum()),
        top10_drop=remove_group(by_effect[:n_remove]),bottom10_drop=remove_group(by_effect[-n_remove:]),
        ablation_n=n_remove, single_edge_max_flips=max(flip_counts,default=0),
        single_edge_any_flip_n=int(np.count_nonzero(flip_counts)), single_edge_count=len(edges),
        single_edge_test_flips=flip_counts, single_edge_rows_and_cols=edges.tolist(),
        single_edge_fit_logit_mse=np.asarray(scores_fit).tolist(), single_edge_test_logit_mse=np.asarray(scores_test).tolist(),
        bit_alignment=bits_match['alignment'],clause_alignment=clause_match['alignment'],
        bit_matches=bits_match['details'],clause_matches=clause_match['details'])


def _c_crossfit_job(job):
    from sklearn.model_selection import StratifiedKFold
    source, fold, folds, topk, width, warm_steps, refit_steps, seed, budgets, initialization = job
    with np.load(source, allow_pickle=False) as pack:
        weights = {name:pack[name].astype(float) for name in ('W1','b1','W2','b2','W3','b3')}
        X, y = pack['Xall'].astype(float), pack['yall']
        clauses = json.loads(str(pack['clauses_json']))
    cv = StratifiedKFold(n_splits=folds,shuffle=True,random_state=57219)
    fit,test = list(cv.split(X,y))[fold]
    fold_seed = seed + 99991*fold
    if initialization == 'binary-patterns':
        if (topk,width) != (4,24):
            raise ValueError('Exact binary patterns require Top-4 and width 24.')
        initial_params = exact_binary_input_sae(X[fit])
    elif initialization == 'learned':
        initial_params = None
    else:
        raise ValueError('Unknown initialization: ' + str(initialization))
    trial = run_c_sparsity_trial(weights,X[fit],X[test],y[test],fold_seed,
              budgets=tuple(budgets),width=width,topk=topk,warm_steps=warm_steps,refit_steps=refit_steps,initial_params=initial_params)
    metrics = []
    for stage in trial['matrices']:
        row = _c_audit_stage(weights, X, fit, test, clauses, stage, topk)
        row.update(method=stage['method'],keep_fraction=stage['keep_fraction'])
        metrics.append(row)
    return dict(initialization=initialization,refit_steps=refit_steps,source=Path(source).stem,fold=fold,n_folds=folds,topk=topk,width=width,seed=fold_seed,
        fit_ids=fit.tolist(),test_ids=test.tolist(),audit=metrics,trial=trial)


def run_first_layer_c_study(sources, out, *, folds=4, topks=(4,8), width=24, warm_steps=4000,
                            refit_steps=1000, seed=3971, workers=1, initialization='learned', budgets=(1,.75,.5,.375,.25,.125)):
    """Preserve each existing teacher. Evaluate each input outside the SAE fit once per configuration."""
    from concurrent.futures import ProcessPoolExecutor
    if folds < 2 or workers < 1 or not sources or len({Path(p).stem for p in sources}) != len(sources):
        raise ValueError('The study needs distinct teacher filenames, 2+ folds and 1+ workers.')
    out=Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs=[(str(path),fold,folds,k,width,warm_steps,refit_steps,seed,budgets,initialization)
          for path in sources for k in topks for fold in range(folds)]
    def store_trial(result):
        filename=f"{result['source']}_k{result['topk']}_fold{result['fold']}.json"
        (out/filename).write_text(json.dumps(result,allow_nan=False))
        print('Completed',filename,flush=True)
    if workers==1:
        for job in jobs:
            store_trial(_c_crossfit_job(job))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(_c_crossfit_job,jobs):
                store_trial(result)
    return str(out)


def inverse_c_control(weights, x_train, x_test, y_test, input_clause_pairs=()):
    """Analytic signed-change-of-basis comparator for a full-rank square first layer.

    Uses no labels and sets the offset from the calibration inputs. The second
    dictionary copies centered neuron preactivations and therefore has diagonal
    positive/negative readouts. Counts use every real atom, without zero padding.
    """
    import numpy as np
    x_train, x_test = np.asarray(x_train, float), np.asarray(x_test, float)
    y_test = np.asarray(y_test).reshape(-1)
    w, b = np.asarray(weights['W1'],float), np.asarray(weights['b1'],float)
    if w.shape[0] != w.shape[1] or np.linalg.matrix_rank(w) != w.shape[0]:
        raise ValueError('The inverse-coordinate comparator requires a nonsingular square W1.')
    center = x_train.mean(axis=0)
    raw = x_test @ w.T + b
    def logits(raw):
        first = np.maximum(raw,0.)
        second = np.maximum(first @ weights['W2'].T + weights['b2'],0.)
        return second @ weights['W3'].T + weights['b3']
    original = logits(raw)
    literal = (x_test > (x_train.max(0) + x_train.min(0))/2).astype(float)
    def correlations(z,t):
        if t.size == 0:
            return {}
        centered_t = t-t.mean(0)
        centered_z = z-z.mean(0)
        scale = np.linalg.norm(centered_z,axis=0)[:,None]*np.linalg.norm(centered_t,axis=0)[None,:]
        cc = np.divide(centered_z.T@centered_t,scale,out=np.zeros_like(scale),where=scale>0.)
        return dict(mean_best_abs=float(np.max(abs(cc),axis=1).mean()),
                    max_abs=float(abs(cc).max()))
    output = {}
    for name, a in [('literal_axes', np.eye(w.shape[1])), ('neuron_axes', w)]:
        encoded = (x_test - center) @ a.T
        z = np.concatenate((np.maximum(encoded,0.),np.maximum(-encoded,0.)),axis=1)
        inv = np.linalg.inv(a)
        dec = np.concatenate((inv, -inv),axis=1)
        c = w @ dec
        readout = z @ c.T + w @ center + b
        predictions = logits(readout)
        atoms_live = np.any(z>1e-10,axis=0)
        clause = (np.stack([literal[:,i]*literal[:,j] for i,j in input_clause_pairs],1)
                  if len(input_clause_pairs) else np.zeros((len(x_test),0)))
        output[name] = dict(real_atoms=len(atoms_live),live_atoms=int(atoms_live.sum()),total_entries=c.size,
            zero_entries=int((abs(c) <= 1e-10).sum()),mean_active=float((z>1e-10).sum(1).mean()),
            maximum_active=int((z>1e-10).sum(1).max()),mean_reconstruction_square=float(np.mean((z@dec.T+center-x_test)**2)),
            maximum_preactivation_error=float(abs(readout-raw).max()),
            maximum_logit_error=float(abs(predictions-original).max()),
            agreement=int((predictions.argmax(1)==original.argmax(1)).sum()),
            accuracy=int((predictions.argmax(1)==y_test).sum()),n=len(x_test),
            literal_corr=correlations(z,literal),clause_corr=correlations(z,clause))
    return dict(W_condition=float(np.linalg.cond(w)), methods=output)


def _read_c_study_rows(paths):
    import pandas as pd
    rows=[]
    for path in sorted(paths):
        block=json.loads(path.read_text())
        labels=block['trial']['rows']
        for audit,meta in zip(block['audit'],labels,strict=True):
            assert (audit['method'],audit['keep_fraction']) == (meta['method'],meta['keep_fraction'])
            assert abs(audit['teacher_agree_n']/audit['test_n']-meta['agreement'])<1e-8
            assert meta['teacher_accuracy']==1.0
            assert abs(meta['mean_active']-audit['mean_active'])<1e-8
            s={k:v for k,v in audit.items() if isinstance(v,(float,int,str))}
            s.update(network=block['source'],k=block['topk'],fold=block['fold'],seed=block['seed'],
                     heldout_accuracy=audit['teacher_agree_n']/audit['test_n'],
                     original_accuracy=meta['teacher_accuracy'],
                     top_removed_correct=audit['top10_drop']['correct'],
                     bottom_removed_correct=audit['bottom10_drop']['correct'],
                     top_removed_flips=audit['top10_drop']['changed'],
                     bottom_removed_flips=audit['bottom10_drop']['changed'],
                     allowed_zero_residual=meta['max_forbidden_abs'])
            rows.append(s)
    return pd.DataFrame(rows)

def _aggregate_c_study_rows(s):
    groups=['network','k','keep_fraction','method']
    ag=s.groupby(groups,as_index=False).agg(
        heldout_correct=('teacher_agree_n','sum'),heldout_total=('test_n','sum'),
        input_r2=('input_r2','mean'),logit_nrmse=('logit_nrmse','mean'),
        pre_r2=('pre_r2','mean'),bit_alignment=('bit_alignment','mean'),clause_alignment=('clause_alignment','mean'),
        varying_atoms=('fit_varying','mean'),mean_active=('mean_active','mean'),
        c_nonzeros=('raw_nnz','mean'),c_total=('C_size','mean'),var_col_edges=('varying_edge_count','mean'),
        top_removed_correct=('top_removed_correct','sum'),bottom_removed_correct=('bottom_removed_correct','sum'),
        single_edge_any_flip=('single_edge_any_flip_n','sum'),tested_edges=('single_edge_count','sum'),
        single_edge_max_flips=('single_edge_max_flips','max'),forbidden_leak=('allowed_zero_residual','max'))
    ag['accuracy']=ag.heldout_correct/ag.heldout_total
    return ag



def summarize_first_layer_c(results_dir):
    """Rebuild the aggregate CSVs and figures from the per-fold parameters and audited metrics."""
    import pandas as pd
    root=Path(results_dir)
    scans=[('long_trials','learned'),('pattern','binary-patterns'),('trials','short learned pilot')]
    all_rows=[]
    for folder,initial in scans:
        paths=sorted((root/folder).glob('*.json'))
        if paths:
            frame=_read_c_study_rows(paths)
            frame['initialization']=initial
            all_rows.append(frame)
    rows=pd.concat(all_rows,ignore_index=True)
    stats=[]
    for name,frame in rows.groupby('initialization'):
        grouped=_aggregate_c_study_rows(frame)
        grouped['initialization']=name
        stats.append(grouped)
    stats=pd.concat(stats,ignore_index=True)
    rows.to_csv(root/'fold_metrics.csv',index=False)
    stats.to_csv(root/'pooled_metrics.csv',index=False)
    data=stats.query("network == 'original' and initialization == 'learned'")
    def sweep(k,method,metric):
        dense=data.query("k==@k and method=='dense'").iloc[0]
        sparse=data.query("k==@k and method==@method").sort_values('keep_fraction',ascending=False)
        return np.r_[0,100*(1-sparse.keep_fraction)],np.r_[dense[metric],sparse[metric]]
    blue,orange,gray,teal='#225CA0','#AD541B','#726C83','#037E70'
    fig,axes=plt.subplots(1,3,figsize=(13.5,5.05))
    series=[
        (8,'joint','accuracy','Refit SAE',blue,'o'),(8,'frozen','accuracy','Prune frozen SAE',orange,'s'),
        (8,'random','accuracy','Random deletion',gray,'^'),
        (8,'joint','input_r2','Up to 8 active',blue,'o'),(4,'joint','input_r2','Up to 4 active',teal,'D'),
        (8,'joint','bit_alignment','Input literals',teal,'D'),(8,'joint','clause_alignment','DNF clauses',orange,'s')]
    for ax,items,title,ylab,ylim in zip(axes,(series[:3],series[3:5],series[5:]),
            ('Decision accuracy','Input reconstruction','Feature readability'),
            ('Correct held-out decisions (%)','Input variance explained (%)','Mean held-out correlation'),
            ((48,104),(-2,104),(.23,.78))):
        for k,method,metric,label,color,marker in items:
            x,y=sweep(k,method,metric)
            ax.plot(x,y if metric.endswith('alignment') else 100*y,lw=2.2,ms=5,
                    marker=marker,color=color,label=label)
        ax.axvline(62.5,lw=.8,color='#888888',linestyle=':',zorder=0)
        ax.set(xlabel='Zeros in C (%)',ylabel=ylab,ylim=ylim,xlim=(-3,90))
        ax.set_xticks([0,25,50,62.5,75,87.5],labels=['0','25','50','62.5','75','87.5'])
        ax.tick_params(labelsize=9);ax.set_title(title,loc='left',fontsize=13,fontweight='bold',pad=12)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.16)
        ax.legend(loc='lower left',fontsize=9,frameon=False)
    fig.subplots_adjust(left=.063,right=.984,top=.77,bottom=.21,wspace=.34)
    fig.suptitle('What survives as the first-layer C becomes sparse?',x=.064,y=.965,ha='left',fontsize=20,fontweight='bold')
    fig.text(.065,.838,'Original three-clause DNF  |  24 features  |  Four held-out folds covering all 256 inputs',fontsize=11,color='#444444')
    fig.text(.065,.047,'Accuracy and readability use up to eight active features. Literal and clause matches are chosen on training inputs and scored on held-out inputs.',fontsize=9,color='#444444')
    fig.savefig(root/'first_layer_C_results.png',dpi=165,facecolor='white');plt.close(fig)
    # Same fit and column positions along its nested path, with a shared color scale.
    trial=json.loads((root/'long_trials'/'original_k8_fold0.json').read_text())
    stages=[s for s in trial['trial']['matrices'] if s['method']=='dense'
            or (s['method']=='joint' and s['keep_fraction']==.375)]
    fig,axes=plt.subplots(2,1,figsize=(9.6,5.3))
    vmax=max(np.max(np.abs(s['C'])) for s in stages)
    for ax,stage in zip(axes,stages):
        c=np.array(stage['C'])
        image=ax.imshow(c,aspect='auto',cmap='RdBu_r',vmin=-vmax,vmax=vmax,interpolation='nearest')
        ax.set_ylabel('Neuron');ax.set_yticks(np.arange(8));ax.set_xticks(np.arange(24))
        ax.set_title('Dense starting dictionary' if stage['method']=='dense' else 'Refit dictionary with 72 of 192 coefficients',loc='left',fontsize=11)
    axes[-1].set_xlabel('SAE feature index')
    fig.subplots_adjust(left=.09,right=.835,top=.86,bottom=.12,hspace=.58)
    fig.suptitle('The same first layer in two learned dictionaries',x=.09,ha='left',y=.98,fontsize=16,fontweight='bold')
    fig.colorbar(image,cax=fig.add_axes([.87,.22,.018,.50]),label='Coefficient in C')
    fig.savefig(root/'first_layer_C_matrices.png',dpi=165,facecolor='white');plt.close(fig)
    return str(root/'pooled_metrics.csv')


# %% CELL 6 -- RUN EXPERIMENT(S) AND BUILD ZIPS

def run_one(clauses,idx):
    seed=SEED+1000+17*idx
    set_seed(seed)
    clauses=normalize_dnf(clauses)
    run_dir=OUT_ROOT/f'DNF_{idx:03d}'
    # Clean this DNF's artifacts to avoid stale files leaking into blind ablations.
    if run_dir.exists(): shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True,exist_ok=True)
    print('\n========== DNF',idx,'==========')
    t=time.perf_counter()
    net,bits,labels,train_info=train_network(clauses,seed)
    print('  trained network in',round(time.perf_counter()-t,1),'s')
    rng=np.random.default_rng(seed+50)
    fit_rows=rng.integers(0,len(bits),size=SAE_ANALYSIS_N)
    fit_inputs=bits[fit_rows]*INPUT_SCALE
    saes,sae_stats=fit_four_saes(net,fit_inputs,seed)
    maps=build_virtual_maps(net,saes)
    probe_ids=choose_probe_rows(bits,net,seed+333,N_EXECUTIONS)
    probes=bits[probe_ids]
    ex=make_executions(net,saes,probes*INPUT_SCALE)
    gated=gated_maps(ex,maps)
    metrics,aux=assess_fidelity(net,saes,maps,ex,gated)
    train_info['SAEs']=sae_stats
    print('  fidelity:',json.dumps({k:round(v,5) for k,v in metrics.items()},indent=2))
    edge_audit = None
    if EDGE_AUDIT_ROTATIONS or MATCHED_SAE_TRIALS:
        truth_executions = make_executions(net, saes, bits * INPUT_SCALE)
    if MATCHED_SAE_TRIALS:
        first_seed = 50000 + 10000*idx
        matched = run_matched_dictionary_test(f'DNF_{idx:03d}', bits, clauses, truth_executions, maps,
                                              range(first_seed, first_seed + MATCHED_SAE_TRIALS))
        write_matched_results([matched], run_dir / 'PRIVATE_MATCHED_SAE_RESULTS.zip')
    if EDGE_AUDIT_ROTATIONS:
        edge_audit = direct_edge_audit(bits, clauses, truth_executions, maps,
                                       EDGE_AUDIT_SEED + idx, EDGE_AUDIT_ROTATIONS)
        print_edge_summary(edge_audit)
    blind,private=save_blind_pack(run_dir,net,saes,maps,ex,gated,metrics,probes,bits,labels,clauses,train_info,edge_audit)
    print('  BLIND package (give this to Astra):',run_dir/'BLIND_FOR_ASTRA.zip')
    print('  PRIVATE answer (keep this from Astra):',run_dir/'PRIVATE_DO_NOT_SEND.zip')
    return dict(index=idx,blind_zip=str(run_dir/'BLIND_FOR_ASTRA.zip'),
                private_zip=str(run_dir/'PRIVATE_DO_NOT_SEND.zip'),metrics=metrics,
                truth_accuracy=train_info['truth_accuracy'])

def score_guess(clauses_guess, private_key_path):
    """Run ONLY AFTER Astra has committed its guessed clause list."""
    key=json.loads(Path(private_key_path).read_text())
    guess=normalize_dnf(clauses_guess)
    bits=np.asarray(key['all_bits'],dtype=np.float32)
    gt=np.asarray(key['true_labels'],dtype=np.int64)
    yhat=dnf_y(bits,guess)
    def canonical(dnf):return frozenset(frozenset(c) for c in normalize_dnf(dnf))
    return dict(exact_structural_match=canonical(guess)==canonical(key['clauses']),
                truth_table_accuracy=float(np.mean(yhat==gt)),
                disagreement_count=int(np.sum(yhat!=gt)),num_cases=len(gt))

def main():
    OUT_ROOT.mkdir(parents=True,exist_ok=True)
    if USER_DNFS:
        if len(USER_DNFS)<N_DNFS:raise ValueError('Supply at least N_DNFS formulas or USER_DNFS=[] for random')
        chosen=USER_DNFS[:N_DNFS]
    else:chosen=[random_dnf(SEED+1000+17*i) for i in range(N_DNFS)]
    results=[]
    for i,c in enumerate(chosen):results.append(run_one(c,i))
    jwrite(OUT_ROOT/'private_run_summary.json',results)
    allzip=OUT_ROOT/'ALL_DNF_BLIND_PACKS.zip'
    with zipfile.ZipFile(allzip,'w',zipfile.ZIP_DEFLATED) as z:
        for row in results:z.write(row['blind_zip'],arcname=f'DNF_{row["index"]:03d}_BLIND_FOR_ASTRA.zip')
    ownerzip=OUT_ROOT/'ALL_DNF_PRIVATE_KEYS_DO_NOT_SEND.zip'
    with zipfile.ZipFile(ownerzip,'w',zipfile.ZIP_DEFLATED) as z:
        for row in results:z.write(row['private_zip'],arcname=f'DNF_{row["index"]:03d}_OWNER_PRIVATE.zip')
    print('\nALL blind packs:',allzip)
    print('ALL owner keys (never give to Astra):',ownerzip)
    return results

if __name__=='__main__':
    import sys
    if sys.argv[1:2] == ['--transformer-c1-local-study']:
        # C1-only paired-SAE continuation; measure the W1 feature stage locally.
        from transformer_c1_local_study import main as run_transformer_c1_local_cli
        run_transformer_c1_local_cli(sys.argv[2:])
        raise SystemExit(0)
    if sys.argv[1:2] == ['--transformer-sae-study']:
        # Frozen causal transformer with the same sparse-C feature compiler.
        from transformer_sae_study import main as run_transformer_sae_cli
        run_transformer_sae_cli(sys.argv[2:])
        raise SystemExit(0)
    if sys.argv[1:2] == ['--sae-jsae-comparison']:
        # Matched conventional, native sparse-C, and Jacobian SAE training.
        # Uses the existing feature-program compiler and complete cost audit.
        from sae_jsae_study import main as run_sae_jsae_cli
        run_sae_jsae_cli(sys.argv[2:])
        raise SystemExit(0)
    if sys.argv[1:2] == ['--sae-bridge-study']:
        # Reconstruct fixed SAE2 features from SAE1 codes through sparse C0.
        # The experiment bundle supplies the companion sae_bridge_*.py modules.
        from sae_bridge_study import main as run_sae_bridge_cli
        run_sae_bridge_cli(sys.argv[2:])
        raise SystemExit(0)
    if sys.argv[1:2] == ['--cd-cost-study']:
        # The computation-cost bundle supplies the companion cd_*.py modules.
        from cd_cost_study import main as run_cd_cost_cli
        run_cd_cost_cli(sys.argv[2:])
        raise SystemExit(0)
    if sys.argv[1:2] == ['--first-layer-c']:
        import argparse
        parser = argparse.ArgumentParser(description='Cross-fit one input SAE on saved frozen DNF teachers.')
        parser.add_argument('--teachers', nargs='+', required=True, help='NPZ teachers from the study archive')
        parser.add_argument('--out', default='first_layer_C_trials')
        parser.add_argument('--initialization', choices=['learned','binary-patterns'], default='learned')
        parser.add_argument('--folds', type=int, default=4)
        parser.add_argument('--topks', type=int, nargs='+', default=[4,8])
        parser.add_argument('--width', type=int, default=24)
        parser.add_argument('--warm-steps', type=int, default=4000)
        parser.add_argument('--refit-steps', type=int, default=1000)
        parser.add_argument('--seed', type=int, default=3971)
        parser.add_argument('--workers', type=int, default=1)
        args=vars(parser.parse_args(sys.argv[2:]))
        print(run_first_layer_c_study(args.pop('teachers'),args.pop('out'),**args))
        raise SystemExit(0)
    if sys.argv[1:2] == ['--summarize-first-layer-c']:
        import argparse
        parser = argparse.ArgumentParser(description='Summarize the first-layer C traces and draw the figures.')
        parser.add_argument('--results', required=True)
        print(summarize_first_layer_c(parser.parse_args(sys.argv[2:]).results))
        raise SystemExit(0)
    if sys.argv[1:2] == ['--hard-general-sae']:
        import argparse
        from importlib import import_module
        cli=argparse.ArgumentParser(description='Reproduce the larger held-out dictionary stress tests.')
        cli.add_argument('--out',default='Hard_general_SAE_results.zip')
        cli.add_argument('--workers',type=int,default=1)
        cli.add_argument('--corpus',default=None,help='Previously saved coarse-token corpus or stress result ZIP containing it')
        args=cli.parse_args(sys.argv[2:])
        print(import_module(Path(__file__).stem).run_hard_general_suite(args.out,workers=args.workers,corpus=args.corpus))
        raise SystemExit(0)
    if sys.argv[1:2] == ['--general-sae']:
        import argparse
        from importlib import import_module
        parser=argparse.ArgumentParser(description='Study generic sparse changes and local response features in frozen networks.')
        parser.add_argument('--out',default='General_SAE_results.zip')
        parser.add_argument('--workers',type=int,default=1)
        for flag in ('--blind-pack','--private-pack','--replica-pack','--prior-results'):parser.add_argument(flag)
        args=parser.parse_args(sys.argv[2:])
        packs=(args.blind_pack,args.private_pack,args.replica_pack,args.prior_results)
        print(import_module(Path(__file__).stem).run_general_sae_study(args.out,args.workers,packs if any(packs) else None))
        raise SystemExit(0)
    if sys.argv[1:2] == ['--single-network-sae']:
        import argparse
        parser=argparse.ArgumentParser(description='Train and audit feature dictionaries on individual frozen DNF and CNF classifiers.')
        parser.add_argument('--out',default='Single_network_SAE_results.zip')
        parser.add_argument('--workers',type=int,default=1)
        for flag in ('--blind-pack','--private-pack','--replica-pack','--prior-results'):parser.add_argument(flag)
        args=parser.parse_args(sys.argv[2:])
        packs=(args.blind_pack,args.private_pack,args.replica_pack,args.prior_results)
        from importlib import import_module
        project_module=import_module(Path(__file__).stem)
        print(project_module.run_single_sae_study(args.out,args.workers,packs if any(packs) else None))
        raise SystemExit(0)
    if sys.argv[1:2] == ['--extend-rate-sae']:
        import argparse
        parser=argparse.ArgumentParser(description='Train on fresh Boolean networks, shared-clause mixtures, continuous factors and measured targets.')
        parser.add_argument('--out',default='SAE_extension_results.zip')
        parser.add_argument('--workers',type=int,default=1)
        args=parser.parse_args(sys.argv[2:])
        output=run_extended_sae_study(args.out,args.workers)
        print(output,extended_sae_figures(output,output.parent),sep='\n')
        raise SystemExit(0)
    if sys.argv[1:2] == ['--plot-rate-sae']:
        import argparse
        parser=argparse.ArgumentParser(description='Render the extension graphs from its saved result ZIP.')
        parser.add_argument('--results',default='SAE_extension_results.zip')
        parser.add_argument('--directory',default='.')
        args=parser.parse_args(sys.argv[2:])
        print(extended_sae_figures(args.results,args.directory))
        raise SystemExit(0)
    if sys.argv[1:2] == ['--rate-sae-study']:
        import argparse
        parser=argparse.ArgumentParser(description='Train Top-K SAEs to reduce encoded affine readout cost.')
        parser.add_argument('--suite', choices=(*RATE_SAE_SUITES,'all'), default='all')
        parser.add_argument('--out', default='Rate_SAE_results.zip')
        for flag in ('--blind-pack','--private-pack','--replica-pack','--prior-results'):
            parser.add_argument(flag)
        parser.add_argument('--workers',type=int,default=1)
        args=parser.parse_args(sys.argv[2:])
        print(run_rate_sae_study(args.suite,args.out,args.blind_pack,args.private_pack,args.replica_pack,
                                 args.prior_results,args.workers))
        raise SystemExit(0)
    if sys.argv[1:2] == ['--fit-rate-sae']:
        import argparse
        parser=argparse.ArgumentParser(description='Fit a dictionary using h_train, train_targets, h_valid, valid_targets_train, valid_targets_valid from an NPZ file.')
        parser.add_argument('--data',required=True)
        parser.add_argument('--out',required=True)
        parser.add_argument('--width',type=int,default=32)
        parser.add_argument('--topk',type=int,default=8)
        parser.add_argument('--steps',type=int,default=72)
        parser.add_argument('--epsilon',type=float,default=.2)
        parser.add_argument('--seed',type=int,default=0)
        parser.add_argument('--future-tasks',type=int,default=128)
        args=vars(parser.parse_args(sys.argv[2:]))
        print(fit_rate_sae_file(args.pop('data'),args.pop('out'),**args))
        raise SystemExit(0)
    if sys.argv[1:2] == ['--learn-dictionaries']:
        import argparse
        parser=argparse.ArgumentParser(description='Train dictionaries and audit held-out interpretability.')
        parser.add_argument('--suite', choices=(*DISCOVERY_SUITES,'all'),default='all')
        parser.add_argument('--out',default='Dictionary_discovery_results.zip')
        parser.add_argument('--blind-pack')
        parser.add_argument('--private-pack')
        parser.add_argument('--replica-pack')
        parser.add_argument('--prior-results',help='C_simplicity_results.zip containing the saved CNF weights')
        parser.add_argument('--workers',type=int,default=1)
        args=parser.parse_args(sys.argv[2:])
        print(run_dictionary_discovery(args.suite,args.out,args.blind_pack,args.private_pack,args.replica_pack,
                                       args.prior_results,args.workers))
        raise SystemExit(0)
    if sys.argv[1:2] == ['--simplicity-study']:
        import argparse
        parser = argparse.ArgumentParser(description='Analyze affine computation in DNF, CNF, digits and wine feature coordinates.')
        parser.add_argument('--suite', choices=(*C_STUDY_SUITES, 'all'), default='all')
        parser.add_argument('--out', default='C_simplicity_study.zip')
        parser.add_argument('--blind-pack')
        parser.add_argument('--private-pack')
        parser.add_argument('--replica-pack')
        parser.add_argument('--matched-results')
        parser.add_argument('--workers', type=int, default=1)
        args = parser.parse_args(sys.argv[2:])
        print(run_c_simplicity_study(args.suite, args.out, args.blind_pack, args.private_pack,
                                     args.replica_pack, args.matched_results, args.workers))
        raise SystemExit(0)
    if sys.argv[1:2] == ['--matched-saes']:
        import argparse
        parser = argparse.ArgumentParser(description='Compare independent Top-K SAEs on archived DNF networks.')
        parser.add_argument('--blind-pack', required=True)
        parser.add_argument('--private-pack', required=True)
        parser.add_argument('--replica-pack')
        parser.add_argument('--trials', type=int, default=192)
        parser.add_argument('--replica-trials', type=int, default=128)
        parser.add_argument('--out', default='DNF_matched_SAE_results.zip')
        args = parser.parse_args(sys.argv[2:])
        print(run_saved_matched_suite(args.blind_pack, args.private_pack, args.out,
                                      args.trials, args.replica_pack, args.replica_trials))
        raise SystemExit(0)
    if HARD_GENERAL_SAE:
        print(run_hard_general_suite(HARD_GENERAL_OUTPUT,workers=SIMPLICITY_WORKERS))
    elif GENERAL_SAE:
        packs=(*EDGE_AUDIT_SAVED_PACKS,MATCHED_REPLICA_PACK,DISCOVERY_PRIOR_RESULTS) if EDGE_AUDIT_SAVED_PACKS else None
        print(run_general_sae_study(GENERAL_SAE_OUTPUT,SIMPLICITY_WORKERS,packs))
    elif SINGLE_NETWORK_SAE:
        packs = (*EDGE_AUDIT_SAVED_PACKS, MATCHED_REPLICA_PACK, DISCOVERY_PRIOR_RESULTS) if EDGE_AUDIT_SAVED_PACKS else None
        print(run_single_sae_study(SINGLE_NETWORK_OUTPUT, SIMPLICITY_WORKERS, packs))
    elif EXTEND_RATE_SAE:
        result = run_extended_sae_study(EXTENDED_RATE_OUTPUT, SIMPLICITY_WORKERS)
        print(extended_sae_figures(result, Path(result).parent))
    elif RATE_SAE_SUITE is not None:
        blind, private = EDGE_AUDIT_SAVED_PACKS or (None, None)
        print(run_rate_sae_study(RATE_SAE_SUITE, RATE_SAE_OUTPUT, blind, private,
                                 MATCHED_REPLICA_PACK, DISCOVERY_PRIOR_RESULTS, SIMPLICITY_WORKERS))
    elif DISCOVERY_SUITE is not None:
        blind, private = EDGE_AUDIT_SAVED_PACKS or (None, None)
        print(run_dictionary_discovery(DISCOVERY_SUITE, DISCOVERY_OUTPUT, blind, private,
                                       MATCHED_REPLICA_PACK, DISCOVERY_PRIOR_RESULTS, SIMPLICITY_WORKERS))
    elif SIMPLICITY_SUITE is not None:
        blind, private = EDGE_AUDIT_SAVED_PACKS or (None, None)
        print(run_c_simplicity_study(SIMPLICITY_SUITE, SIMPLICITY_OUTPUT, blind, private,
                                     MATCHED_REPLICA_PACK, SIMPLICITY_MATCHED_RESULTS, SIMPLICITY_WORKERS))
    elif EDGE_AUDIT_SAVED_PACKS is not None and MATCHED_SAE_TRIALS:
        linked = run_saved_matched_suite(*EDGE_AUDIT_SAVED_PACKS, OUT_ROOT / 'PRIVATE_MATCHED_SAE_RESULTS.zip',
                                        trials=MATCHED_SAE_TRIALS, replica_pack=MATCHED_REPLICA_PACK,
                                        replica_trials=MATCHED_REPLICA_TRIALS, legacy_topk=SAE_TOPK)
        print('Private matched results:', linked)
    elif EDGE_AUDIT_SAVED_PACKS is not None:
        saved_audit = replay_saved_edge_audit(*EDGE_AUDIT_SAVED_PACKS, rotations=EDGE_AUDIT_ROTATIONS,
                                              seed=EDGE_AUDIT_SEED, legacy_topk=SAE_TOPK)
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        jwrite(OUT_ROOT / 'private_replay_edge_audit.json', saved_audit)
        print_edge_summary(saved_audit)
    else:
        RUN_RESULTS=main()
    if not HARD_GENERAL_SAE and not GENERAL_SAE and not SINGLE_NETWORK_SAE and not EXTEND_RATE_SAE and RATE_SAE_SUITE is None and DISCOVERY_SUITE is None and SIMPLICITY_SUITE is None and DOWNLOAD_IN_COLAB and EDGE_AUDIT_SAVED_PACKS is None:
        try:
            from google.colab import files as colab_files  # type: ignore
        except ImportError:
            pass
        else:
            colab_files.download(str(OUT_ROOT/'ALL_DNF_BLIND_PACKS.zip'))
            colab_files.download(str(OUT_ROOT/'ALL_DNF_PRIVATE_KEYS_DO_NOT_SEND.zip'))
