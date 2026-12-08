"""Verified transfer of the author's COCO Mask R-CNN weights to one class."""
import hashlib
import json
from pathlib import Path

import torch
from mmengine.hooks import Hook

COCO_TINY_1X_ID = '1lmA0_pBQbvuMkJD1R5m3oS_2jXaSy3N3'
RESET_PREFIXES = (
    'roi_head.bbox_head.fc_cls.',
    'roi_head.bbox_head.fc_reg.',
    'roi_head.mask_head.conv_logits.',
)


def download_coco_weights(path, download=False):
    path = Path(path)
    if not path.is_file() and download:
        import gdown
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.download')
        if not gdown.download(id=COCO_TINY_1X_ID, output=str(temporary), quiet=False):
            raise RuntimeError('Official COCO download failed. Supply --weights /path/to/coco-model.pth.')
        checkpoint = torch.load(temporary, map_location='cpu', weights_only=False)
        if not isinstance(checkpoint, dict) or 'state_dict' not in checkpoint:
            raise ValueError('The downloaded file is not a full MMDetection checkpoint.')
        del checkpoint
        temporary.replace(path)
    if not path.is_file():
        raise FileNotFoundError(f'{path}\nRun with --download-pretrained to download the official full COCO model.')
    return path


def transfer_coco_state(model, source):
    """Keep every shared tensor and reset only the six class-output tensors."""
    state = {k.removeprefix('module.'): v for k, v in source.items() if isinstance(v, torch.Tensor)}
    target = model.state_dict()
    reset = [k for k in target if k.startswith(RESET_PREFIXES)]
    if len(reset) != 6:
        raise ValueError(f'Expected 6 class-output tensors, found {reset}')
    shared = [k for k in target if k not in reset]
    missing = [k for k in shared if k not in state]
    mismatched = [k for k in shared if k in state and state[k].shape != target[k].shape]
    unexpected = sorted(set(state) - set(target))
    if missing or mismatched or unexpected:
        raise ValueError(f'COCO architecture mismatch: missing={missing[:10]}, '
                         f'shape_mismatch={mismatched[:10]}, unexpected={unexpected[:10]}')
    components = ('backbone.', 'neck.', 'rpn_head.', 'roi_head.bbox_head.', 'roi_head.mask_head.')
    if any(not any(k.startswith(prefix) for k in shared) for prefix in components):
        raise ValueError('Full backbone, FPN, RPN, box and mask feature weights are required.')
    if state['roi_head.bbox_head.fc_cls.weight'].shape[0] != 81:
        raise ValueError('Expected the official 80-class COCO detector (81 classification outputs).')
    if state['roi_head.mask_head.conv_logits.weight'].shape[0] != 80:
        raise ValueError('Expected 80 COCO mask outputs.')
    before = {k: target[k].detach().clone() for k in reset}
    incompatible = model.load_state_dict({k: state[k] for k in shared}, strict=False)
    if set(incompatible.missing_keys) != set(reset) or incompatible.unexpected_keys:
        raise RuntimeError(f'Unexpected loading result: {incompatible}')
    actual = model.state_dict()
    for key in shared:
        if not torch.equal(actual[key].detach().cpu(), state[key].detach().cpu()):
            raise RuntimeError(f'Transferred value verification failed: {key}')
    for key in reset:
        if not torch.equal(actual[key], before[key]):
            raise RuntimeError(f'Class output was unexpectedly overwritten: {key}')
    return dict(
        loaded_tensors=len(shared), reset_tensors=reset,
        components={prefix.rstrip('.'): sum(k.startswith(prefix) for k in shared) for prefix in components},
        loaded_parameter_values=sum(target[k].numel() for k in shared),
        verified=True)


class CocoTransferHook(Hook):
    # MMEngine initializes heads before before_train. Transfer afterwards so
    # default init_weights cannot silently overwrite the COCO feature weights.
    priority = 'VERY_HIGH'

    def __init__(self, path=None, report=None):
        self.path = Path(path) if path is not None else None
        self.report = report

    def before_train(self, runner):
        if self.path is None:
            return  # Resume preserves provenance without reapplying COCO weights.
        checkpoint = torch.load(self.path, map_location='cpu', weights_only=False)
        if not isinstance(checkpoint, dict) or 'state_dict' not in checkpoint:
            raise ValueError('Expected a full official COCO checkpoint containing state_dict.')
        self.report = transfer_coco_state(runner.model, checkpoint['state_dict'])
        del checkpoint
        digest = hashlib.sha256()
        with self.path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                digest.update(chunk)
        self.report.update(source=str(self.path), sha256=digest.hexdigest())
        (Path(runner.work_dir) / 'coco-transfer-report.json').write_text(json.dumps(self.report, indent=2))
        runner.logger.info(f'COCO TRANSFER VERIFIED: {self.report["loaded_tensors"]} shared tensors, '
                           f'{len(self.report["reset_tensors"])} class-output tensors reset. '
                           f'Components: {self.report["components"]}')

    def before_save_checkpoint(self, runner, checkpoint):
        if self.report:
            checkpoint['meta']['coco_pretraining'] = self.report
