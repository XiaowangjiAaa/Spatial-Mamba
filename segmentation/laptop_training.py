"""Local single-GPU checkpointing and cooperative pause support."""
from contextlib import contextmanager
import os
from pathlib import Path
import re
import signal
import uuid

import torch
from mmengine.dataset import worker_init_fn as default_worker_init_fn
from mmengine.hooks import CheckpointHook, Hook
from mmengine.registry import FUNCTIONS
from mmengine.runner import Runner


@FUNCTIONS.register_module()
def laptop_worker_init(worker_id, num_workers, seed, rank=0):
    # Ctrl+C is handled by the training process; workers must finish the batch.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    default_worker_init_fn(worker_id, num_workers=num_workers, rank=rank, seed=seed)


@contextmanager
def training_lock(work_dir):
    import fcntl
    work_dir.mkdir(parents=True, exist_ok=True)
    with (work_dir / '.train.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another process is using {work_dir}; choose another --work-dir.') from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    required = {'state_dict', 'optimizer', 'param_schedulers', 'meta'}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError('Not a complete training checkpoint (model/optimizer/scheduler/meta required)')
    if not isinstance(checkpoint['meta'].get('iter'), int):
        raise ValueError('Checkpoint has no valid iteration counter')
    return checkpoint


def resolve_checkpoint(work_dir, explicit=None):
    if explicit is not None:
        path = Path(explicit).expanduser().resolve()
        return path, read_checkpoint(path)['meta']
    candidates = set(work_dir.glob('iter_*.pth'))
    marker = work_dir / 'last_checkpoint'
    if marker.is_file():
        # Resolve by basename too, so moving a run between machines works.
        name = marker.read_text().strip().replace('\\', '/').split('/')[-1]
        if name:
            candidate = work_dir / name
            if candidate.is_file():
                candidates.add(candidate)
    def order(path):
        match = re.fullmatch(r'iter_(\d+)\.pth', path.name)
        return (int(match[1]) if match else -1, path.stat().st_mtime_ns)
    for path in sorted(candidates, key=order, reverse=True):
        try:
            meta = read_checkpoint(path)['meta']
            return path.resolve(), meta
        except Exception as error:
            print(f'Skipping unreadable checkpoint {path.name}: {error}', flush=True)
    if candidates or marker.exists():
        raise RuntimeError(f'No readable full checkpoint in {work_dir}. Specify --resume PATH or a new --work-dir.')
    return None, None


def close_dataloaders(runner):
    """Join persistent workers before Python's multiprocessing atexit handler."""
    seen = set()
    for name in ('_train_loop', '_val_loop', '_test_loop'):
        loop = getattr(runner, name, None)
        loader = getattr(loop, 'dataloader', None)
        infinite = getattr(loop, 'dataloader_iterator', None)
        for iterator in (getattr(loader, '_iterator', None), getattr(infinite, '_iterator', None)):
            shutdown = getattr(iterator, '_shutdown_workers', None)
            if shutdown is not None and id(iterator) not in seen:
                seen.add(id(iterator))
                shutdown()


class AtomicRunner(Runner):
    def save_checkpoint(self, out_dir, filename, *args, **kwargs):
        directory = Path(out_dir)
        temporary = f'.{filename}.{uuid.uuid4().hex}.tmp'
        temporary_path = directory / temporary
        try:
            super().save_checkpoint(out_dir, temporary, *args, **kwargs)
            with temporary_path.open('rb') as stream:
                os.fsync(stream.fileno())
            os.replace(temporary_path, directory / filename)
            directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            temporary_path.unlink(missing_ok=True)

    def resume(self, *args, **kwargs):
        super().resume(*args, **kwargs)
        state = self.optim_wrapper.state_dict()
        steps = [int(value['step']) for value in state['state'].values() if 'step' in value]
        self.logger.info(
            f'FULL RESUME: iter={self.iter}, optimizer_step={max(steps, default=0)}, '
            f'AMP_scale={state.get("loss_scaler", {}).get("scale")}, '
            f'lr={state["param_groups"][0]["lr"]}')


class LaptopPauseHook(Hook):
    priority = 'LOWEST'  # Save after optimizer and LR scheduler updates.

    def __init__(self, settings, verify_updates=False):
        self.settings = settings
        self.verify_updates = verify_updates
        self.requested = False
        self.paused = False
        self.announced = False

    @contextmanager
    def signals(self):
        previous = {}
        def request(signum, frame):
            self.requested = True
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, request)
        try:
            yield
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)

    def before_train(self, runner):
        if self.verify_updates:
            self.before_head = self.head_weights(runner.model).detach().clone()
        runner.logger.info(f'Training controls active (PID {os.getpid()}). Press Ctrl+C once to save and pause.')

    @staticmethod
    def head_weights(model):
        if hasattr(model, 'roi_head'):
            return model.roi_head.mask_head.conv_logits.weight
        return model.decode_head.conv_seg.weight

    def before_save_checkpoint(self, runner, checkpoint):
        checkpoint['meta']['laptop_training'] = self.settings

    def _pause(self, runner, completed):
        if self.paused:
            return
        hook = next(h for h in runner.hooks if isinstance(h, CheckpointHook))
        hook._save_checkpoint_with_step(
            runner, completed, dict(epoch=runner.epoch, iter=completed))
        runner.train_loop.stop_training = True
        runner.train_loop.val_begin = runner.train_loop.max_iters + 1
        self.paused = True
        runner.logger.info(f'PAUSED SAFELY at iter {completed}. Run the same command to resume from {hook.last_ckpt}')

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if not self.requested:
            return
        if not self.announced:
            runner.logger.info('Pause requested; finishing this gradient accumulation cycle before saving.')
            self.announced = True
        if runner.optim_wrapper.should_update():
            self._pause(runner, runner.iter + 1)

    def after_val_epoch(self, runner, metrics=None):
        if self.requested and not self.paused:
            self._pause(runner, runner.iter)
