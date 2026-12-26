"""Compatibility shim for running the paper SEUF code on the local B200 stack.

The SEUF release targets an older PyTorch scheduler implementation that used a
non-strict zip when applying learning rates. PyTorch 2.12 uses strict=True,
which fails after DeepSpeed ZeRO-3 consolidates optimizer parameter groups.
This restores the old non-strict scheduler behavior without changing SEUF
training code or YAML hyperparameters.
"""

try:
    from torch.optim import lr_scheduler as _lr_scheduler
except Exception:
    _lr_scheduler = None


def _patch_lrscheduler() -> None:
    if _lr_scheduler is None:
        return

    scheduler_cls = getattr(_lr_scheduler, "LRScheduler", None)
    if scheduler_cls is None or getattr(scheduler_cls, "_seuf_non_strict_update_lr", False):
        return

    enable_get_lr_call = _lr_scheduler._enable_get_lr_call
    update_param_group_val = _lr_scheduler._update_param_group_val
    param_groups_val_list = _lr_scheduler._param_groups_val_list

    def _update_lr_non_strict(self, epoch=None):
        with enable_get_lr_call(self):
            if epoch is None:
                self.last_epoch += 1
                values = self.get_lr()
            else:
                self.last_epoch = epoch
                if hasattr(self, "_get_closed_form_lr"):
                    values = self._get_closed_form_lr()
                else:
                    values = self.get_lr()

        for param_group, lr in zip(self.optimizer.param_groups, values):
            update_param_group_val(param_group, "lr", lr)

        self._last_lr = param_groups_val_list(self.optimizer, "lr")

    scheduler_cls._update_lr = _update_lr_non_strict
    scheduler_cls._seuf_non_strict_update_lr = True

    legacy_cls = getattr(_lr_scheduler, "_LRScheduler", None)
    if legacy_cls is not None and legacy_cls is not scheduler_cls:
        legacy_cls._update_lr = _update_lr_non_strict
        legacy_cls._seuf_non_strict_update_lr = True


_patch_lrscheduler()
