"""Frozen site-wise representations and full-vocabulary candidate controls."""
import torch
from torch import nn
from ..sd1.neural import Encoder, _cfg, _read, _save, _weights, ce
from ..sd11.neural import _fit, token_projection
from ..scaling.train import norm, standard


def encoder(path, rep, seed, pilot, rows, embedding):
    n = len(rows['TRAIN']['y'])
    if path.with_suffix('.sha256').exists():
        state = _read(path)
        if (state['method'],state['seed'],state['n']) != (rep,seed,n):
            raise ValueError("Encoder mismatch")
        return state
    torch.manual_seed(seed)
    net = Encoder(rep,512,'B').cuda()
    def xy(role):
        d = rows[role]
        x = torch.cat((d['h'], embedding[d['b']]),1).cuda()
        return x, d['y'].long().cuda()
    x,y = xy('TRAIN')
    stats = norm(x)
    state = dict(method=rep, seed=seed, n=n, norm=tuple(a.cpu() for a in stats))
    if rep != 'RANDOM':
        vx,vy = xy('SELECT')
        state['training'] = _fit(net,(standard(x,stats),y),(standard(vx,stats),vy),
                                 seed,_cfg(n,pilot),rep)
    state['weights'] = _weights(net)
    _save(path,state)
    return state


@torch.no_grad()
def bank(rows, state):
    w = state['weights']
    return nn.functional.linear(standard(rows['h'],[a[:576] for a in state['norm']]),
                                w['encoder.weight'],w['encoder.bias']).relu()


class Linear(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.head = nn.Linear(d,49152)

    def forward(self,x):
        return self.head(x)

    def loss(self,x,y):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda and torch.is_grad_enabled()):
            logits = self.head(x)
        return ce(logits,y)


@torch.no_grad()
def probabilities(head,x,ids):
    return torch.cat([head(a).softmax(1).gather(1,i) for a,i in
                      zip(x.split(512),torch.as_tensor(ids,device=x.device,dtype=torch.long).split(512))]).cpu().numpy()


def vocab(kind, state, rows, banks, embedding, lists, roles, seed, pilot):
    """Fresh FIT token-specific linear or frozen native TRAIN head. No candidate filtering."""
    def design(role):
        return torch.cat((banks[role],embedding[rows[role]['b']]),1).cuda()
    torch.manual_seed(seed)
    net = Linear(banks['FIT'].shape[1]+576).cuda()
    if kind == 'native':
        net.load_state_dict({k:v for k,v in state['weights'].items() if k.startswith('head.')})
        mu,inv = [v[576:].cuda() for v in state['norm']]
        def features(role):
            x = design(role)
            x[:,-576:] = standard(x[:,-576:],(mu,inv))
            return x
        diag, ck = dict(state['training']), dict(native=True)
    else:
        x = design('FIT')
        stats = norm(x)
        def features(role):
            return standard(design(role),stats)
        diag = _fit(net,(standard(x,stats),rows['FIT']['y'].long().cuda()),
                    (features('TUNE'),rows['TUNE']['y'].long().cuda()),
                    seed,_cfg(len(x),pilot),'linear')
        ck = dict(weights=_weights(net), norm=tuple(v.cpu() for v in stats))
    out = [probabilities(net.head,features(role),lists[role][0]) for role in roles]
    return *out,diag,ck,sum(p.numel() for p in net.parameters())
