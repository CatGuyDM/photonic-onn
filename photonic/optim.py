import numpy as np


class Adam:
    def __init__(self, network, lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.network = network
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_count = 0
        params = network.parameter_dict()
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, lr_scale=1.0):
        self.step_count += 1
        params = self.network.parameter_dict()
        grads = self.network.gradient_dict()
        bias1 = 1.0 - self.beta1**self.step_count
        bias2 = 1.0 - self.beta2**self.step_count
        lr = self.lr * lr_scale

        for key, value in params.items():
            g = grads[key]
            if self.weight_decay and key.endswith("weight"):
                g = g + self.weight_decay * value
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * g
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * g * g
            mhat = self.m[key] / bias1
            vhat = self.v[key] / bias2
            self.network.assign(key, value - lr * mhat / (np.sqrt(vhat) + self.eps))
