"""GPU smoke test; no datasets or pretrained weights are downloaded."""
import os
import sys
from pathlib import Path

import torch
import selective_scan_cuda_oflex_rh
import dwconv2d

assert torch.__version__.split('+')[0] == '2.0.1', torch.__version__
assert torch.version.cuda == '11.8', torch.version.cuda
assert torch.cuda.is_available(), 'GPU is not available in WSL'
print('Python:', sys.version)
print('PyTorch:', torch.__version__, '| GPU:', torch.cuda.get_device_name(0))
project = Path(os.environ.get('PROJECT', Path(__file__).resolve().parent))
sys.path.insert(0, str(project / 'classification'))
from models.spatialmamba import SpatialMamba, StateFusion
from Dwconv.dwconv_layer import DepthwiseFunction

torch.manual_seed(0)
# Small batch, full Tiny topology; training exercises selective_scan backward.
model = SpatialMamba(dims=64, depths=[2, 4, 8, 4], d_state=1).cuda()
model.train()
x = torch.randn(1, 3, 224, 224, device='cuda', requires_grad=True)
logits = model(x)
assert logits.shape == (1, 1000)
assert torch.isfinite(logits).all(), 'Nonfinite training output'
logits.square().mean().backward()
assert x.grad is not None and torch.isfinite(x.grad).all(), 'Invalid input gradients'
torch.cuda.synchronize()
print('Tiny FP32 forward/backward: OK')
del logits, x
model.zero_grad(set_to_none=True)
# Evaluation exercises the fused custom depthwise path.
model.eval()
with torch.no_grad():
    logits = model(torch.randn(1, 3, 224, 224, device='cuda'))
assert torch.isfinite(logits).all(), 'Nonfinite evaluation output'
torch.cuda.synchronize()
print('Tiny evaluation / fused depthwise: OK')
# This repository exports forward-only custom depthwise kernels. Its training
# path uses F.conv2d; the custom kernel is used only for fused evaluation.
# Validate the supported interface rather than calling unexported backward ops.
with torch.no_grad():
    for kernel_size in (3,):
        x = torch.randn(1, 8, 16, 16, device='cuda')
        w = torch.randn(8, 1, kernel_size, kernel_size, device='cuda')
        for has_bias in (False, True):
            bias = torch.randn(8, device='cuda') if has_bias else None
            padding = kernel_size // 2
            y = DepthwiseFunction.apply(x, w, bias, padding, padding, has_bias)
            reference = torch.nn.functional.conv2d(x, w, bias, padding=padding, groups=8)
            torch.testing.assert_close(y, reference, atol=1e-4, rtol=1e-4)
    # The 11x11 kernel is specialized for the sparse fusion pattern, not an
    # arbitrary dense convolution. Compare the actual module's two paths.
    fusion = StateFusion(8).cuda()
    for parameter in fusion.parameters():
        parameter.normal_()
    x = torch.randn(1, 8, 16, 16, device='cuda')
    reference = fusion.train()(x)
    actual = fusion.eval()(x)
    torch.testing.assert_close(actual, reference, atol=1e-4, rtol=1e-4)
torch.cuda.synchronize()
print('Custom depthwise 3x3 and sparse 11x11 StateFusion vs PyTorch: OK')
import importlib.util
if importlib.util.find_spec('mmcv') is not None:
    from mmcv.ops import nms
    import mmdet, mmseg, mmpretrain
    boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]], device='cuda')
    scores = torch.tensor([0.9, 0.8], device='cuda')
    _, keep = nms(boxes, scores, 0.5)
    assert keep.tolist() == [0], keep
    print('OpenMMLab imports and CUDA NMS: OK')
print('ENVIRONMENT CHECK PASSED')
