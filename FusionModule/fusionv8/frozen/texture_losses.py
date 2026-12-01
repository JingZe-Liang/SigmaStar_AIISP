"""Same frequency-aware objective for both strategies; only target source differs."""
import torch
from multiscale import bands
import torch.nn.functional as F
from raw_target_v8 import separated_target


def crop(x, halo):
    return x[..., halo:-halo, halo:-halo] if halo else x


def mean(x, mask):
    expanded=torch.broadcast_to(mask,x.shape)
    return (x*expanded).sum() / expanded.sum().clamp_min(1)


def hp(x, size):
    return x - F.avg_pool2d(x, size, 1, size//2, count_include_pad=False)


def proxy(pred, selection):
    confidence = pred['confidence'].detach().float()
    weights = confidence * selection[:,:,None,None,None] * (confidence >= .2)
    count = (weights > 0).sum(1)
    target = (pred['aligned_noisy'].detach().float()*weights).sum(1) / weights.sum(1).clamp_min(1e-6)
    mask = (count >= 2).float() * (weights.sum(1)/count.clamp_min(1)).clamp(0,1)
    return target, mask


def objective(model, batch, branch, halo, deterministic=False):
    clean = batch.get('clean')
    inputs = {k:v for k,v in batch.items() if k not in ('clean','target_noisy','target_guide','target_valid','use_separated_target')}
    if branch == 'warmup':
        pred = model(inputs, match_objective=True)
        return pred['match_loss'], {'matching': float(pred['match_loss'].detach())}
    b,n = batch['base'].shape[0], batch['neighbors_base'].shape[1]
    support = batch['base'].new_zeros((b,n))
    if deterministic:
        support[:,::2] = 1
    else:
        # Independent support/target groups for real Noise2Noise supervision.
        order = torch.rand((b,n),device=support.device).argsort(1)
        support.scatter_(1, order[:,:n//2], 1)
    model_support = None
    if branch == 'detail':
        model_support = torch.stack((support, 1-support),1) if clean is not None else support
        if clean is None and 'target_noisy' in batch and bool(batch.get('use_separated_target',torch.tensor(True)).all()):
            # Both controls use identical legacy two-group anchors when a distant
            # target is available. The extra branch sees their union, not target RAW.
            model_support=torch.stack((support,1-support),1)
    pred = model(inputs, support=model_support)
    if clean is None:
        if 'target_noisy' in batch and bool(batch.get('use_separated_target',torch.tensor(True)).all()):
            target,mask=separated_target(batch)
        else:
            target, mask = proxy(pred, 1-support if branch == 'detail' else torch.ones_like(support))
        mask = mask * pred['static_mask']
    else:
        target, mask = clean.float(), pred['static_mask'].float()
    # The motion output is exactly 2DNR by construction; only reliable static
    # pixels can provide a gradient to temporal fusion and temporal detail.
    output = pred['fused'] if branch == 'alpha' else pred['output']
    value, target = output.float(), target.detach().float()
    local_mask = crop(mask,halo)
    scale = 3795.0/32.0
    reconstruction = mean(crop(((value-target)*scale).square(),halo),local_mask)
    # Erode validity so high-pass support never includes rejected target pixels.
    safe = 1-F.max_pool2d((mask <= 0).float(),7,1,3)
    frequency_mask = crop(mask*safe,halo)
    frequency = sum(mean(crop(((hp(value,s)-hp(target,s))*scale).square(),halo),frequency_mask)
                    for s in (3,7))/2
    lowpass = mean(crop((F.avg_pool2d((value-target)*scale,7,1,3,count_include_pad=False)).square(),halo),frequency_mask)
    # Same frequency weighting in the v7 control and the candidate. This
    # revision follows v1's measured texture regression; it is not a claim of
    # improvement until the scene-paired clean validation passes.
    loss = reconstruction + 2.0*frequency + .1*lowpass
    if branch == 'alpha':
        delta_bands = bands((pred['temporal']-pred['base']).float())
        target_bands = bands(target-pred['base'].float())
        band_losses=[]
        for index in range(3):
            delta=delta_bands[:,index]; desired=target_bands[:,index]
            numerator=F.avg_pool2d((desired*delta).sum(1,keepdim=True),5,1,2)
            denominator=F.avg_pool2d(delta.square().sum(1,keepdim=True),5,1,2)
            oracle=(numerator/denominator.clamp_min(1e-8)).clamp(0,1).detach()
            band_losses.append(mean(crop((pred['band_gates'][:,index:index+1].float()-oracle).square(),halo),local_mask.amin(1,keepdim=True)))
        gate=sum(band_losses)/3
        motion=mean(crop(pred['band_gates'].float().square(),halo),crop(pred['motion_mask'],halo))
        loss=loss+.1*gate+.05*motion

    else:
        # A small penalty controls amplification of temporal noise; it is not a
        # reward for arbitrary edge energy or a sharpening target.
        loss = loss + .001*crop((pred['residual'].float()*scale).square(),halo).mean()
    raw_mse = mean(crop((value-target).square(),halo),local_mask)
    stats = {'reconstruction': float(reconstruction.detach()), 'highpass': float(frequency.detach()),
        'lowpass': float(lowpass.detach()), 'mse':float(raw_mse.detach()),
        'coverage':float((local_mask>0).float().mean()),
        'static_fraction':float(crop(pred['static_mask'],halo).mean()),
        'alpha_mean':float(crop(pred['alpha'],halo).mean().detach()),
        'residual_abs_dn':float(crop(pred['residual'],halo).abs().mean().detach())*3795}
    if clean is not None:
        stats['psnr_static'] = -10*__import__('math').log10(max(stats['mse'],1e-12)) if stats['coverage'] else 0.
    return loss, stats
