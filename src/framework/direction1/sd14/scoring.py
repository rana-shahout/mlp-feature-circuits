"""Candidate-wise scores, with prefix-shared affine work factored exactly."""
import math
import torch
from torch import nn
from ..sd13.scoring import inputs, labels, _forest


class Head(nn.Module):
    def __init__(self,d,kind,width):
        super().__init__()
        self.kind = kind
        self.first = nn.Linear(d+34,width if kind=='mlp' else 1)
        if kind=='mlp':
            self.out = nn.Linear(width,1)
        if kind=='bilinear':
            self.u = nn.Linear(d-107,width,bias=False)
            self.v = nn.Linear(32,width,bias=False)

    def forward(self,x,c):
        d = x.shape[1]
        prefix = nn.functional.linear(x,self.first.weight[:,:d],self.first.bias)
        local = nn.functional.linear(c,self.first.weight[:,d:])
        z = prefix[:,None]+local
        if self.kind=='mlp':
            return self.out(z.relu()).squeeze(-1)
        if self.kind=='bilinear':
            return z.squeeze(-1)+(self.u(x[:,107:])[:,None]*self.v(c[:,:,2:])).sum(-1)
        return z.squeeze(-1)


class Batches:
    """Keep each list intact. Standardize all routes with the same FIT moments."""
    def __init__(self,views,ys):
        self.x = {role:torch.as_tensor(v.context,device='cuda') for role,v in views.items()}
        self.y = {role:torch.as_tensor(labels(views[role],y),device='cuda',dtype=torch.float32)
                  for role,y in ys.items()}
        self.ids = {role:torch.as_tensor(v.ids,device='cuda',dtype=torch.long) for role,v in views.items()}
        self.table = torch.as_tensor(views['FIT'].table,device='cuda')
        self.rank = torch.arange(10,device='cuda',dtype=torch.float32)
        x = self.x['FIT']
        self.d = x.shape[1]
        sd,mu = torch.std_mean(x,dim=0,unbiased=False)
        total = square = 0
        for idx in torch.arange(len(x),device='cuda').split(4096):
            c = self.local('FIT',idx).double()
            total = total+c.sum((0,1))
            square = square+c.square().sum((0,1))
        m = total/(10*len(x))
        self.mean = torch.cat([mu,m.float()])
        self.std = torch.cat([sd,(square/(10*len(x))-m.square()).clamp_min(0).sqrt().float()]).clamp_min(1e-4)
        self.z = {role:(v-mu)/self.std[:self.d] for role,v in self.x.items()}

    def local(self,role,idx):
        return torch.cat([self.rank[None,:,None].expand(len(idx),-1,-1),
                          self.x[role][idx,1:11,None],self.table[self.ids[role][idx]]],2)

    def batch(self,role,idx):
        return self.z[role][idx],(self.local(role,idx)-self.mean[self.d:])/self.std[self.d:]


def train(data,kind,width,seed,pilot,score_role):
    torch.manual_seed(seed)
    net = Head(data.d,kind,width).cuda()
    loss = nn.functional.binary_cross_entropy_with_logits

    @torch.no_grad()
    def predict(role):
        return torch.cat([net(*data.batch(role,i)) for i in
                          torch.arange(len(data.x[role]),device='cuda').split(2048)])

    def phase(role,epochs,batch):
        opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01,fused=True)
        rng = torch.Generator(device='cuda').manual_seed(seed)
        history = []
        n = len(data.x[role])
        best = math.inf
        for epoch in range(1,epochs+1):
            total = torch.zeros((),device='cuda')
            for idx in torch.randperm(n,device='cuda',generator=rng).split(batch):
                opt.zero_grad(set_to_none=True)
                ce = loss(net(*data.batch(role,idx)),data.y[role][idx])
                ce.backward()
                opt.step()
                total += ce.detach()*len(idx)
            tr = float(total/n)
            if not math.isfinite(tr):
                raise FloatingPointError(role)
            record = dict(train=tr,epoch=epoch)
            history.append(record)
            if role=='TRAIN':
                continue
            val = float(loss(predict('TUNE'),data.y['TUNE']))
            if not math.isfinite(val):
                raise FloatingPointError('TUNE')
            record.update(tune=val)
            if val < best:
                best,chosen = val,epoch
                weights = {k:v.detach().clone() for k,v in net.state_dict().items()}
            elif epoch-chosen>=3:
                break
        diag = dict(history=history,steps=len(history)*math.ceil(n/batch))
        if role=='FIT':
            net.load_state_dict(weights)
            diag.update(epoch=chosen,tune=best,
                        converged=epoch-chosen>=3 or (epoch>=4 and val>=history[-4]['tune']*.99),
                        overfit=any(a['tune']>best*1.01 and a['train']<history[chosen-1]['train']
                                    for a in history[chosen:]))
        return diag

    pre = phase('TRAIN',2 if pilot else (8 if len(data.x['TRAIN'])<=100000 else 5),2048) if 'TRAIN' in data.x else None
    diag = phase('FIT',2 if pilot else 12,1024)
    if pre:
        diag['pretrain'] = pre
    with torch.no_grad():
        idx = torch.arange(min(len(data.x['TUNE']),1024),device='cuda')
        x,c = data.batch('TUNE',idx)
        if kind=='affine':
            # Translating the context must not change within-list score differences.
            a,b = net(x,c),net(torch.zeros_like(x),c)
            err = float(((a-a[:,:1])-(b-b[:,:1])).abs().max())
            if err > 1e-4:
                raise ValueError('Additive cancellation failed')
            diag['cancellation_error'] = err
        elif kind=='mlp':
            hidden = net.first(torch.cat((x[:,None].expand(-1,10,-1),c),2)).relu()
            diag['inactive_tune_sample'] = int((hidden.amax((0,1))==0).sum())
    state = dict(weights={k:v.cpu() for k,v in net.state_dict().items()},mean=data.mean.cpu(),std=data.std.cpu())
    return (predict(score_role).sigmoid().cpu().numpy(),predict('TUNE').sigmoid().cpu().numpy(),
            diag,state,sum(p.numel() for p in net.parameters()))
