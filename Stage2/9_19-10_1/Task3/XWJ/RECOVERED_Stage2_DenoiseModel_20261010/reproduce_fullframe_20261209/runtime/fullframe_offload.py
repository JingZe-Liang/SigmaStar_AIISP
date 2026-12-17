"""Stream independent operations while keeping each full spatial feature on CPU."""
from collections.abc import Callable
import math
import time
import torch


def _rows(x: torch.Tensor, start: int, stop: int, tail_dims: int) -> torch.Tensor:
    """Read rows in logical prefix order without copying a full noncontiguous map."""
    tail = x.shape[-tail_dims:]
    if x.is_contiguous():
        return x.view(-1, *tail)[start:stop]
    indexes = torch.arange(start, stop, dtype=torch.long)
    coordinates = []
    for length in reversed(x.shape[:-tail_dims]):
        coordinates.append(indexes.remainder(length))
        indexes = torch.div(indexes, length, rounding_mode='floor')
    return x[tuple(reversed(coordinates))]


def install_leaf_offload(model: torch.nn.Module, device: torch.device, *,
                         row_batch: int = 65536, progress: Callable | None = None):
    """Offload token operations and whole-frame convolutions; never crop spatially."""
    if row_batch <= 0:
        raise ValueError('row_batch must be positive')
    originals = []
    stats = {'pointwise_calls': 0, 'conv_calls': 0, 'pointwise_rows': 0,
             'conv_full_spatial_frames': 0, 'row_batch': row_batch}
    for name, module in list(model.named_modules()):
        if isinstance(module, (torch.nn.Linear, torch.nn.LayerNorm)) or type(module).__name__ == 'Mlp_GEGLU':
            original = module.forward
            originals.append((module, original))
            def streamed(x, *args, _module=module, _original=original, _name=name, **kwargs):
                if x.device.type != 'cpu':
                    return _original(x, *args, **kwargs)
                if args or kwargs or x.dtype != torch.float32:
                    raise ValueError('Only the FP32 single-tensor evaluation path is supported')
                if _module.training:
                    raise ValueError('Offload inference requires eval mode')
                if isinstance(_module, torch.nn.LayerNorm):
                    tail_dims = len(_module.normalized_shape)
                    out_tail = tuple(_module.normalized_shape)
                elif isinstance(_module, torch.nn.Linear):
                    tail_dims, out_tail = 1, (_module.out_features,)
                else:
                    tail_dims, out_tail = 1, (_module.fc2.out_features,)
                prefix = tuple(x.shape[:-tail_dims])
                count = math.prod(prefix)
                output = torch.empty((*prefix, *out_tail), dtype=x.dtype, device='cpu')
                output_rows = output.view(count, *out_tail)
                try:
                    _module.to(device)
                    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                        for start in range(0, count, row_batch):
                            stop = min(start + row_batch, count)
                            batch = _rows(x, start, stop, tail_dims).to(device)
                            predicted = _original(batch)
                            if predicted.shape != (stop - start, *out_tail) or predicted.dtype != torch.float32:
                                raise ValueError(f'Unexpected token output for {_name}: {predicted.shape}')
                            output_rows[start:stop].copy_(predicted.to('cpu'))
                            del batch, predicted
                finally:
                    _module.to('cpu')
                stats['pointwise_calls'] += 1
                stats['pointwise_rows'] += count
                if progress:
                    progress({'event': 'pointwise', 'module': _name, 'rows': count})
                return output
            module.forward = streamed
        elif isinstance(module, torch.nn.Conv3d):
            if module.kernel_size[0] != 1 or module.stride[0] != 1 or module.padding[0] != 0 or module.dilation[0] != 1:
                raise ValueError(f'Temporal convolution is not frame-independent: {name}')
            original = module.forward
            originals.append((module, original))
            def conv(x, *args, _module=module, _original=original, _name=name, **kwargs):
                if x.device.type != 'cpu':
                    return _original(x, *args, **kwargs)
                if args or kwargs or x.dtype != torch.float32 or x.ndim != 5:
                    raise ValueError('Expected FP32 [B,C,D,H,W]')
                if _module.training:
                    raise ValueError('Offload inference requires eval mode')
                output = None
                try:
                    _module.to(device)
                    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                        for b in range(x.shape[0]):
                            for d in range(x.shape[2]):
                                frame = x[b:b+1, :, d:d+1, :, :].to(device)
                                predicted = _original(frame)
                                if predicted.shape[:3] != (1, _module.out_channels, 1):
                                    raise ValueError('Unexpected full-frame convolution output')
                                if output is None:
                                    output = torch.empty((x.shape[0], _module.out_channels, x.shape[2],
                                                          *predicted.shape[3:]), dtype=x.dtype, device='cpu')
                                output[b:b+1, :, d:d+1, :, :].copy_(predicted.to('cpu'))
                                del frame, predicted
                                stats['conv_full_spatial_frames'] += 1
                finally:
                    _module.to('cpu')
                stats['conv_calls'] += 1
                if progress:
                    progress({'event': 'conv', 'module': _name, 'input_shape': list(x.shape)})
                return output
            module.forward = conv
    original_features = model.forward_features
    originals.append((model, original_features, 'forward_features'))
    def features(x):
        x1 = model.stage1(x)
        x2 = model.stage2(x1)
        x3 = model.stage3(x2)
        x4 = model.stage4(x3)
        x = model.stage5(x4)
        del x4
        x = model.stage6(x + x3)
        del x3
        x = model.stage7(x + x2)
        del x2
        x = x + x1
        del x1
        for layer in model.stage8:
            x = layer(x)
        x = x.permute(0, 2, 3, 4, 1)
        x = model.norm(x)
        return x.permute(0, 4, 1, 2, 3)
    model.forward_features = features

    def restore():
        for item in reversed(originals):
            target, original = item[:2]
            setattr(target, item[2] if len(item) == 3 else 'forward', original)
    return restore, stats
