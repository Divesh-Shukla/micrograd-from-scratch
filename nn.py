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

class Layer:
    def __init__(self, nin, nout):
        self._neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        out = []
        for neuron in self._neurons:
            out.append(neuron(x))
        return out

    def parameters(self):
        out = []
        for neurons in self._neurons:
            out += neurons.parameters()
        return out

class MLP:
    def __init__(self, nin, nouts):
        self._sizes = [nin]+nouts
        self._layers = [Layer(self._sizes[i],self._sizes[i+1]) for i in range(len(self._sizes)-1)]

    def __call__(self, x):
        for layers in self._layers:
            x = layers(x)
        return x

    def parameters(self):
        out = []
        for layers in self._layers:
            out += layers.parameters()
        return out
    
           

if __name__ == "__main__":

    L = Layer(3, 4)
    outs = L([2.0, 3.0, -1.0])
    print(outs)                    # 4 Values, each between -1 and 1
    print(len(L.parameters()))     # predict first: 4 neurons × (3 weights + 1 bias) = ?

    