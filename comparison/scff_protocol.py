"""SCFF adaptation for the benchmark MLP.

Reference: neurophysics-cnrsthales/contrastive-forward-forward,
4ee4537139a321a4927e385e1f04155817a42510. This is not the original architecture.
"""
import torch
from torch import nn
from torch.nn import functional as F
from benchmark_hinton_ff_dd import dd_gradient


def standardize(x):
    dims = tuple(range(1, x.ndim))
    return (x-x.mean(dims, keepdim=True))/(x.std(dims, keepdim=True)+1e-10)


def pairs(a, b):
    """One negative per sample, using a nonzero cyclic offset (not class labels)."""
    if len(a) < 2:
        raise ValueError('SCFF requires at least two samples per minibatch')
    shift = int(torch.randint(1, len(a), (), device=a.device))
    return torch.cat((a,b),1), torch.cat((a,b.roll(shift,0)),1)


def goodness_loss(pos, neg, settings):
    gp, gn = F.relu(pos).square().mean(1), F.relu(neg).square().mean(1)
    penalty = gp.abs().mean()
    return (F.softplus(settings['positive_threshold']-gp).mean()
            + F.softplus(gn-settings['negative_threshold']).mean()
            + settings['penalty']*penalty)


def settings():
    first = dict(lr=.001, decay=.0001, gamma=1., period=1000,
                 positive_threshold=4., negative_threshold=6., penalty=.0001, epochs=100)
    later = dict(lr=.001, decay=.0001, gamma=1., period=1500,
                 positive_threshold=1., negative_threshold=1., penalty=0., epochs=100)
    return [first] + [later.copy() for _ in range(5)]


class SCFF(nn.Module):
    def __init__(self):
        super().__init__()
        dims = [784] + [50] * 5 + [10]
        self.blocks = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))

    def local(self, x, i, propagate=True):
        block = self.blocks[i]
        x = standardize(x.flatten(1))
        if i == 0:
            # Tied input weights include the bias once per view.
            a, b = x.chunk(2, 1)
            pre = block(a) + block(b)
        else:
            pre = block(x)
        if not propagate:
            return pre, None
        return pre, F.relu(pre - pre.mean(1, keepdim=True))

    @torch.no_grad()
    def features(self, images):
        x = standardize(images.flatten(1))
        outputs = []
        for i in range(len(self.blocks)):
            if i == 0:
                x = standardize(x)
                x = torch.cat((x, x), 1)
            _, x = self.local(x, i)
            outputs.append(x)
        return torch.cat(outputs, 1)


def update(model, index, pos, neg, optimizer, cfg, dd, generator):
    block = model.blocks[index]
    optimizer.zero_grad(set_to_none=True)
    def objective():
        p, _ = model.local(pos, index, propagate=False)
        n, _ = model.local(neg, index, propagate=False)
        return goodness_loss(p, n, cfg)
    if dd:
        grads = dd_gradient(block,objective,generator,.001)
        for p,g in zip(block.parameters(),grads):
            p.grad = g
    else:
        objective().backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in block.parameters()):
        raise FloatingPointError('Nonfinite SCFF gradient')
    optimizer.step()


class Views(torch.utils.data.Dataset):
    def __init__(self, base):
        self.base = base
        from torchvision.transforms import RandomAffine,ToTensor
        self.shift = RandomAffine(degrees=0,translate=(2/28,2/28))
        self.tensor = ToTensor()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image,label = self.base[index]
        return self.tensor(image),self.tensor(self.shift(image)),self.tensor(self.shift(image)),label


def loaders(c,args):
    from torchvision import datasets,transforms
    from torch.utils.data import DataLoader
    cls = getattr(datasets,c['dataset'])
    raw = cls(str(args.data_root),train=True,download=args.download)
    train = cls(str(args.data_root),train=True,transform=transforms.ToTensor(),download=args.download)
    test = cls(str(args.data_root),train=False,transform=transforms.ToTensor(),download=args.download)
    def loader(data,batch,shuffle,offset):
        return DataLoader(data,batch_size=batch,shuffle=shuffle,num_workers=args.num_workers,
                          generator=torch.Generator().manual_seed(c['seed']+offset))
    return loader(Views(raw),100,True,1),loader(train,64,True,2),loader(test,1000,False,3)


def train(c,args):
    torch.manual_seed(c['seed'])
    if c['model'] != 'mlp':
        raise ValueError('SCFF supports only the MLP benchmark')
    model = SCFF().to(args.device)
    dd = c['method']=='scff_dd'
    model.requires_grad_(not dd)
    generator = torch.Generator(device=args.device).manual_seed(c['seed']+1729)
    unsupervised,supervised,test = loaders(c,args)
    opts = [torch.optim.AdamW(b.parameters(),lr=s['lr'],weight_decay=s['decay'])
            for b,s in zip(model.blocks,c['stages'])]
    steps = [0]*len(opts)
    history = []
    for stage, cfg in enumerate(c['stages']):
        for epoch in range(cfg['epochs']):
            model.train()
            for original, view1, view2, _ in unsupervised:
                a, b = (original, original) if stage == 0 else (view1, view2)
                pos, neg = pairs(standardize(a.to(args.device).flatten(1)),
                                 standardize(b.to(args.device).flatten(1)))
                with torch.no_grad():
                    for i in range(stage):
                        model.blocks[i].eval()
                        _, pos = model.local(pos, i)
                        _, neg = model.local(neg, i)
                update(model, stage, pos, neg, opts[stage], cfg, dd, generator)
                steps[stage] += 1
                # Match the upstream minibatch-counter scheduler offset.
                if (steps[stage] + 1) % cfg['period'] == 0:
                    for group in opts[stage].param_groups:
                        group['lr'] *= cfg['gamma']
            history.append(dict(stage=stage,epoch=epoch+1))
            print(c['dataset'],c['model'],c['method'],c['seed'],'stage',stage,'epoch',epoch+1,flush=True)
    model.eval().requires_grad_(False)
    with torch.no_grad():
        dimension = model.features(torch.zeros(2,1,28,28,device=args.device)).shape[1]
    # Authors fix the readout initialization to seed 42.
    torch.manual_seed(42)
    head = nn.Sequential(nn.Dropout(.2),nn.Linear(dimension,10)).to(args.device)
    head.requires_grad_(not dd)
    opt = torch.optim.Adam(head.parameters(),lr=.001)
    for epoch in range(c['readout_epochs']):
        head.train()
        for x,y in supervised:
            h = model.features(x.to(args.device))
            targets = y.to(args.device)
            def objective():
                return F.cross_entropy(head(h),targets)
            loss = objective() if not dd else None
            if loss is not None and not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite SCFF readout loss')
            opt.zero_grad(set_to_none=True)
            if dd:
                gradients = dd_gradient(head, objective, generator, c['epsilon'])
                for parameter, gradient in zip(head.parameters(), gradients):
                    parameter.grad = gradient
            else:
                loss.backward()
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                   for parameter in head.parameters()):
                raise FloatingPointError('Nonfinite SCFF readout gradient')
            opt.step()
        print('Readout epoch',epoch+1,flush=True)
    head.eval()
    correct = total = 0
    with torch.no_grad():
        for x,y in test:
            logits = head(model.features(x.to(args.device)))
            if not torch.isfinite(logits).all():
                raise FloatingPointError('Nonfinite SCFF evaluation')
            correct += (logits.argmax(1)==y.to(args.device)).sum().item()
            total += len(y)
    return dict(config=c,result=dict(status='complete',test_accuracy_percent=100*correct/total,
                backbone_parameters=sum(p.numel() for p in model.parameters()),
                readout_parameters=sum(p.numel() for p in head.parameters()),readout_dimension=dimension),
                state_dict={k:v.cpu() for k,v in model.state_dict().items()},
                readout_state_dict={k:v.cpu() for k,v in head.state_dict().items()},history=history)
