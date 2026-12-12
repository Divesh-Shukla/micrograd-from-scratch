from engine import Value
import random

class Neuron:
    def __init__(self, nin):
        self._w = [Value(random.uniform(-1,1)) for i in range (nin)]
        self._b = Value(random.uniform(-1,1))

    def __call__(self, x):
        out = 0.0
        for xi,wi in zip(x, self._w):
            out+=xi*wi
        return out

    def parameters(self):
        return self._w + [self._b]