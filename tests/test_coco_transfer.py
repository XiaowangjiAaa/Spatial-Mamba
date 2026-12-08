import unittest
import torch
from torch import nn

from detection.coco_transfer import CocoTransferHook, RESET_PREFIXES, transfer_coco_state


def detector():
    model = nn.Module()
    model.backbone = nn.Linear(4, 4)
    model.neck = nn.Linear(4, 4)
    model.rpn_head = nn.Linear(4, 1)
    model.roi_head = nn.Module()
    model.roi_head.bbox_head = nn.Module()
    model.roi_head.bbox_head.shared_fc = nn.Linear(4, 4)
    model.roi_head.bbox_head.fc_cls = nn.Linear(4, 2)
    model.roi_head.bbox_head.fc_reg = nn.Linear(4, 4)
    model.roi_head.mask_head = nn.Module()
    model.roi_head.mask_head.features = nn.Conv2d(4, 4, 1)
    model.roi_head.mask_head.conv_logits = nn.Conv2d(4, 1, 1)
    return model


def coco_state(model):
    source = {k: torch.full_like(v, .125) for k, v in model.state_dict().items()}
    for prefix, outputs in (('roi_head.bbox_head.fc_cls', 81), ('roi_head.bbox_head.fc_reg', 320)):
        source[prefix + '.weight'] = torch.ones(outputs, 4)
        source[prefix + '.bias'] = torch.ones(outputs)
    source['roi_head.mask_head.conv_logits.weight'] = torch.ones(80, 4, 1, 1)
    source['roi_head.mask_head.conv_logits.bias'] = torch.ones(80)
    return source


class CocoTransferTests(unittest.TestCase):
    def test_all_shared_weights_loaded_and_only_predictors_reset(self):
        model = detector()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        source = coco_state(model)
        report = transfer_coco_state(model, {'module.' + k: v for k, v in source.items()})
        self.assertEqual(len(report['reset_tensors']), 6)
        self.assertTrue(report['verified'])
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key] if key.startswith(RESET_PREFIXES) else source[key], rtol=0, atol=0)

    def test_partial_checkpoint_is_rejected(self):
        model = detector()
        source = coco_state(model)
        del source['roi_head.mask_head.features.weight']
        with self.assertRaisesRegex(ValueError, 'architecture mismatch'):
            transfer_coco_state(model, source)

    def test_wrong_architecture_is_rejected(self):
        model = detector()
        source = coco_state(model)
        source['neck.weight'] = torch.ones(8, 8)
        with self.assertRaisesRegex(ValueError, 'shape_mismatch'):
            transfer_coco_state(model, source)

    def test_resume_preserves_provenance_without_reapplying_weights(self):
        report = dict(verified=True, sha256='saved-source-hash', loaded_tensors=593)
        hook = CocoTransferHook(report=report)
        hook.before_train(None)  # Does not access model or the original file.
        checkpoint = dict(meta={})
        hook.before_save_checkpoint(None, checkpoint)
        self.assertEqual(checkpoint['meta']['coco_pretraining'], report)


if __name__ == '__main__':
    unittest.main()
