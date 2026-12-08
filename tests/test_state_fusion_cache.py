import unittest
import torch
from classification.models.spatialmamba import StateFusion


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA extension test')
class FusionCacheTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.module = StateFusion(8).cuda()
        self.inputs = torch.randn(1, 8, 16, 16, device='cuda')

    def test_parameters_updated_after_validation_refresh_fusion(self):
        with torch.no_grad():
            self.module.eval()(self.inputs)
            self.module.train()
            self.module.kernel_3.mul_(1.2)
            self.module.alpha[0].mul_(1.4)
            expected = self.module(self.inputs)
            actual = self.module.eval()(self.inputs)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)

    def test_loading_checkpoint_refreshes_fusion_in_eval_mode(self):
        with torch.no_grad():
            self.module.eval()(self.inputs)
            state = {k: v.clone() for k, v in self.module.state_dict().items()}
            state['kernel_3'] *= 1.7
            self.module.load_state_dict(state)
            self.assertFalse(hasattr(self.module, '_merge_weight'))
            actual = self.module(self.inputs)
            expected = self.module.train()(self.inputs)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


if __name__ == '__main__':
    unittest.main()
