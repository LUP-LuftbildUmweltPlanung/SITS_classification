'''A wrapper class for optimizer '''
import numpy as np

"""
The Scheduled Optimizer from the Transformer paper
"""

class ScheduledOptim():
    '''A simple wrapper class for learning rate scheduling'''

    def __init__(self, optimizer, d_model, n_warmup_steps, peak_lr=None):
        self._optimizer = optimizer
        self.n_warmup_steps = n_warmup_steps
        self.n_current_steps = 0
        if peak_lr is not None:
            # Explicit peak. The Noam schedule derives it from d_model and warmup:
            # at d=128 / warmup=600 that is 3.6e-3, five times the 7e-4 the schedule
            # was designed for (d=512 / warmup=4000). Both of our deviations push it
            # up, so the model size would otherwise set the learning rate. Rescale so
            # the maximum reached at step == n_warmup_steps is exactly peak_lr.
            self.init_lr = peak_lr / (n_warmup_steps ** -0.5)
        else:
            self.init_lr = np.power(d_model, -0.5)

    def get_lr(self):
        """Current learning rate (for logging)."""
        return self._optimizer.param_groups[0]['lr']

    def state_dict(self):
        return self._optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self._optimizer.load_state_dict(state_dict)

    def step_and_update_lr(self):
        "Step with the inner optimizer"
        self._update_learning_rate()
        self._optimizer.step()

    def zero_grad(self):
        "Zero out the gradients by the inner optimizer"
        self._optimizer.zero_grad()

    def _get_lr_scale(self):
        return np.min([
            np.power(self.n_current_steps, -0.5),
            np.power(self.n_warmup_steps, -1.5) * self.n_current_steps])

    def _update_learning_rate(self):
        ''' Learning rate scheduling per step '''

        self.n_current_steps += 1
        lr = self.init_lr * self._get_lr_scale()

        for param_group in self._optimizer.param_groups:
            param_group['lr'] = lr

