from engine import Value
import random
import copy

class Neuron:
    def __init__(self, nin):
        self._w = [Value(random.uniform(-1,1)) for _ in range(nin)]
        self._b = Value(random.uniform(-1,1))

    def __call__(self, x):
        act = self._b
        for wi,xi in zip(self._w, x):
            act += wi*xi
        return act.tanh()

    def parameters(self):
        return self._w + [self._b]       

if __name__ == "__main__":

    n = Neuron(3)
    out = n([2.0, 3.0, -1.0])
    out.backward()
    print(len(n.parameters()))                  # 4. Why 4?
    print([p._grad for p in n.parameters()])    # 4 non-zero numbers

    