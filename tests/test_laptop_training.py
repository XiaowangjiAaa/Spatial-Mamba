"""Run with: python -m unittest discover -s tests -p test_laptop_training.py"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from mmengine.runner import Runner
from segmentation.laptop_training import AtomicRunner, LaptopPauseHook, resolve_checkpoint, training_lock


class CheckpointTests(unittest.TestCase):
    def test_failed_write_preserves_previous_checkpoint(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / 'iter_4.pth'
            target.write_bytes(b'previous valid checkpoint')
            def fail_save(self, out_dir, filename, *args, **kwargs):
                (Path(out_dir) / filename).write_bytes(b'partial write')
                raise OSError('simulated full disk')
            with patch.object(Runner, 'save_checkpoint', fail_save):
                with self.assertRaises(OSError):
                    AtomicRunner.__new__(AtomicRunner).save_checkpoint(tmp, target.name)
            self.assertEqual(target.read_bytes(), b'previous valid checkpoint')
            self.assertEqual(list(Path(tmp).iterdir()), [target])

    def test_checkpoint_replaced_only_after_success(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / 'iter_4.pth'
            target.write_bytes(b'old')
            def save(self, out_dir, filename, *args, **kwargs):
                (Path(out_dir) / filename).write_bytes(b'new complete checkpoint')
            runner = AtomicRunner.__new__(AtomicRunner)
            with patch.object(Runner, 'save_checkpoint', save):
                runner.save_checkpoint(tmp, target.name)
            self.assertEqual(target.read_bytes(), b'new complete checkpoint')

    def test_corrupt_newest_and_moved_marker_fall_back(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save(dict(state_dict={}, optimizer={}, param_schedulers=[], meta={'iter': 12}), root / 'iter_12.pth')
            (root / 'iter_16.pth').write_bytes(b'interrupted write')
            (root / 'last_checkpoint').write_text('/old/computer/run/iter_16.pth')
            path, meta = resolve_checkpoint(root)
            self.assertEqual(path.name, 'iter_12.pth')
            self.assertEqual(meta['iter'], 12)

    def test_weights_only_checkpoint_is_not_resume(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'weights.pth'
            torch.save({'state_dict': {}}, path)
            with self.assertRaises(ValueError):
                resolve_checkpoint(Path(tmp), explicit=path)

    def test_lock_blocks_second_training_process(self):
        with TemporaryDirectory() as tmp:
            with training_lock(Path(tmp)):
                with self.assertRaises(RuntimeError):
                    with training_lock(Path(tmp)):
                        pass

    def test_sigint_is_cooperative_and_handler_is_restored(self):
        import signal
        old = signal.getsignal(signal.SIGINT)
        hook = LaptopPauseHook({})
        with hook.signals():
            signal.raise_signal(signal.SIGINT)
            self.assertTrue(hook.requested)
        self.assertEqual(signal.getsignal(signal.SIGINT), old)


if __name__ == '__main__':
    unittest.main()
