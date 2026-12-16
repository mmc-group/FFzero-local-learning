"""Local FF updates ported from Hinton's ffcode.zip (2023-02-06).

The MLP ends with a 10-unit goodness layer. Auxiliary classifiers only mine negatives.
"""
import math
import torch
from torch.nn import functional as F


def rms_normalize(x):
    flat = x.flatten(1)
    return (flat / (flat.square().mean(1, keepdim=True).sqrt() + math.exp(-100))).reshape_as(x)


def data_loaders(dataset, args, seed):
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader
    cls = getattr(datasets, dataset)
    train = cls(args.data_root, train=True, download=args.download, transform=transforms.ToTensor())
    test = cls(args.data_root, train=False, download=args.download, transform=transforms.ToTensor())
    if len(train) != 60000 or len(test) != 10000:
        raise ValueError('Expected the full official 60,000/10,000 split')
    common = dict(num_workers=args.num_workers, pin_memory=args.device.startswith('cuda'))
    return (DataLoader(train, batch_size=100, shuffle=False, **common),
            DataLoader(test, batch_size=256, shuffle=False, **common))


def gain(epoch, epochs):
    e = epoch + 1
    return 1. if e <= epochs/2 else (1 + 2*(epochs-e))/epochs


def local_loss(pos_pre, neg_pre, peer_delta):
    pos, neg = F.relu(pos_pre).flatten(1), F.relu(neg_pre).flatten(1)
    threshold = pos.shape[1]
    # 1/2 accounts for the missing factor 2 in ffnew.m's ssq derivative.
    loss = .5*(F.softplus(threshold-pos.square().sum(1)).mean()
               + F.softplus(neg.square().sum(1)-threshold).mean())
    # Apply peer force to preactivations, so inactive ReLUs can revive.
    return loss - .03*(pos_pre.flatten(1)*peer_delta).sum(1).mean()


@torch.no_grad()
def smooth_update(parameters, gradients, velocities, lr, decay):
    for p, g, v in zip(parameters, gradients, velocities):
        if not torch.isfinite(g).all():
            raise FloatingPointError('Nonfinite FF gradient')
        v.mul_(.9).add_(g, alpha=.1)
        if p.ndim > 1:  # weights, not biases or BN affine vectors
            p.mul_(1-lr*decay)
        p.add_(v, alpha=-lr)
        if not torch.isfinite(p).all():
            raise FloatingPointError('Nonfinite FF parameters')


@torch.no_grad()
def sample_wrong(logits, labels):
    logits = logits.clone()
    logits.scatter_(1, labels[:, None], -torch.inf)
    return torch.multinomial(logits.softmax(1), 1).squeeze(1)


@torch.no_grad()
def auxiliary_head_dd_gradients(neutral, heads, labels, generator, epsilon):
    """One central DD direction over every trainable auxiliary head."""
    active = heads[1:]
    sizes = [head.numel() for head in active]
    original = torch.cat([head.flatten() for head in active])
    direction = torch.randn(original.shape, device=original.device,
                            dtype=original.dtype, generator=generator)
    direction /= direction.norm().clamp_min(torch.finfo(direction.dtype).tiny)
    def loss_at(sign):
        parts = (original + sign*epsilon*direction).split(sizes)
        logits = sum(neutral[i] @ part.reshape_as(heads[i])
                     for i, part in enumerate(parts, start=1))
        return F.cross_entropy(logits, labels)
    plus, minus = loss_at(1), loss_at(-1)
    if not torch.isfinite(plus) or not torch.isfinite(minus):
        raise FloatingPointError('Nonfinite auxiliary-head DD probe loss')
    gradient = original.numel()*(plus-minus)/(2*epsilon)*direction
    return [part.reshape_as(head) for part, head in zip(gradient.split(sizes), active)]


def train(model, c, args, overlay, evaluate, dd_gradient=None):
    torch.manual_seed(c['seed'])
    train_loader, test_loader = data_loaders(c['dataset'], args, c['seed'])
    generator = torch.Generator(device=args.device).manual_seed(c['seed']+700001)
    velocities = [[torch.zeros_like(p) for p in block.parameters()] for block in model.blocks]
    means, heads, head_velocities = [], [], []
    with torch.no_grad():
        x = torch.zeros(1,1,28,28,device=args.device)
        model.eval()
        for i in range(len(model.blocks)):
            pre, x = model.local_step(x, i)
            n = pre[0].numel()
            means.append(torch.full((n,), .5, device=args.device))
            heads.append(torch.zeros(n,10,device=args.device))
            head_velocities.append(torch.zeros_like(heads[-1]))
    history = []
    for epoch in range(c['epochs']):
        total_loss = total = 0
        for images, labels in train_loader:
            images, labels = images.to(args.device), labels.to(args.device)
            # Snapshot every local input before updating any layer. No cross-layer gradient.
            model.train()
            pos_inputs = []
            with torch.no_grad():
                x = overlay(images, labels)
                for i in range(len(model.blocks)):
                    pos_inputs.append(x.detach())
                    pre, x = model.local_step(x, i)
                    means[i].mul_(.9).add_(F.relu(pre).flatten(1).mean(0), alpha=.1)
            # Neutral pass and online auxiliary classifier as in ffnew.m.
            model.eval()
            with torch.no_grad():
                x = overlay(images, None)
                neutral = []
                for i in range(len(model.blocks)):
                    pre, x = model.local_step(x, i)
                    neutral.append(rms_normalize(F.relu(pre)).flatten(1))
                logits = sum(neutral[i] @ heads[i] for i in range(1,len(heads)))
                wrong = sample_wrong(logits, labels)
                residual = logits.softmax(1)-F.one_hot(labels,10) if dd_gradient is None else None
                head_dd = (auxiliary_head_dd_gradients(neutral, heads, labels,
                           generator, c['epsilon']) if dd_gradient is not None else None)
                for i in range(1,len(heads)):
                    g = (neutral[i].T @ residual / len(labels) if head_dd is None
                         else head_dd[i-1])
                    head_velocities[i].mul_(.9).add_(g, alpha=.1)
                    heads[i].mul_(1-c['auxiliary_lr']*c['auxiliary_weight_decay'])
                    heads[i].add_(head_velocities[i], alpha=-c['auxiliary_lr'])
                neg_inputs = []
                x = overlay(images, wrong)
                for i in range(len(model.blocks)):
                    neg_inputs.append(x.detach())
                    _, x = model.local_step(x,i)
            for i, block in enumerate(model.blocks):
                delta = (means[i].mean()-means[i]).detach()
                def objective():
                    pp, _ = model.local_step(pos_inputs[i],i)
                    np, _ = model.local_step(neg_inputs[i],i)
                    return local_loss(pp,np,delta)
                params = list(block.parameters())
                if dd_gradient is None:
                    loss = objective()
                    gradients = torch.autograd.grad(loss,params)
                else:
                    with torch.no_grad():
                        gradients = dd_gradient(block,objective,generator,c['epsilon'])
                        loss = objective()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite FF loss')
                smooth_update(params,gradients,velocities[i],
                              c['learning_rate'],c['weight_decay'])
                total_loss += float(loss.detach())*len(labels)
            total += len(labels)
        history.append(dict(epoch=epoch+1,loss=total_loss/total))
        print(c['dataset'],c['model'],c['method'],'seed',c['seed'],'epoch',epoch+1,'loss',total_loss/total,flush=True)
    local, accuracy = evaluate(model,test_loader,args.device)
    return dict(config=c,result=dict(status='complete',layer_accuracy=local,test_accuracy_percent=accuracy),
                history=history,state_dict={k:v.cpu() for k,v in model.state_dict().items()},
                auxiliary_heads=[h.cpu() for h in heads],peer_means=[m.cpu() for m in means])
