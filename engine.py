class Value:
    def __init__(self, data, _prev = (), _op = ''):
        self._data = data
        self._prev = _prev
        self._op = _op
        self._grad = 0.0
        self._backward = lambda:None

    def __add__(self, other):
        out = Value(self._data + other._data, (self,other), '+')
        def _backward():
            self._grad += 1 * out._grad
            other._grad += 1 * out._grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        out = Value(self._data * other._data, (self, other), '*')
        def _backward():
            self._grad += other._data * out._grad
            other._grad += self._data * out._grad
        out._backward = _backward
        return out

    def __sub__(self, other):
        out =  Value(self._data - other._data, (self, other), '-')
        def _backward():
            self._grad += 1 * out._grad
            other._grad += -1 * out._grad
        out._backward = _backward
        return out

    def __repr__(self):
        return f"Value(Data = {self._data})"

    def getVal(self): return self._data

def build_topo(val):
    visited = set()
    order = []

    def make_order(item):
        if item in visited:
            return
        visited.add(item)
        for prev in item._prev:
            make_order(prev)
        order.append(item)

    make_order(val)
    order.reverse()
    return order


def backward(val):
    order = build_topo(val)
    for v in order:
        v._backward()

    
