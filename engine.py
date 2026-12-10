import math

class Value:
    def __init__(self, data, _prev = (), _op = ''):
        self._data = data
        self._prev = _prev
        self._op = _op
        self._grad = 0.0
        self._backward = lambda:None

    def __add__(self, other):
        if isinstance(other, (int, float)):
            other = Value(other)
        out = Value(self._data + other._data, (self,other), '+')
        def _backward():
            self._grad += 1 * out._grad
            other._grad += 1 * out._grad
        out._backward = _backward
        return out

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            other = Value(other)
        out = Value(self._data * other._data, (self, other), '*')
        def _backward():
            self._grad += other._data * out._grad
            other._grad += self._data * out._grad
        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self.__mul__(other)

    def __neg__(self):
        return self*(-1)

    def __sub__(self, other):
        if isinstance(other, (int, float)):
            other = Value(other)
        out =  Value(self._data - other._data, (self, other), '-')
        def _backward():
            self._grad += 1 * out._grad
            other._grad += -1 * out._grad
        out._backward = _backward
        return out

    def __rsub__(self, other):
        return other + (-self)

    def __pow__(self, other):
        assert isinstance(other,(int,float))
        out = Value(self._data**other, (self,), '**')
        def _backward():
            self._grad += other*(self._data**(other-1)) * out._grad
        out._backward = _backward
        return out

    def __truediv__(self, other):
        if isinstance(other,(int, float)):
            other = Value(other)
        return self*other**-1

    def __rtruediv__(self, other):
        if isinstance(other,(int,float)):
            other = Value(other)
        return other*self**-1

    def exp(self):
        out = Value(math.exp(self._data), (self,), 'exp')
        def _backward():
            self._grad += out._data * out._grad
        out._backward = _backward
        return out

    def tanh_from_ops(self):
        e = (2 * self).exp()
        return (e-1)/(e+1)

    def tanh(self):
        out = Value(math.tanh(self._data), (self,), 'tanh')
        def _backwards():
            self._grad += (1-(out._data)**2)*out._grad
        out._backward = _backwards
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

    
if __name__ == "__main__":
    print("1. Using tanh_from_ops:")
    a = Value(0.5); L = a.tanh_from_ops()
    L._grad = 1.0; backward(L)
    print(L._data, math.tanh(0.5))   # both ≈ 0.4621
    print(a._grad)                   # ≈ 0.7864

    print("2. Using tanh:")
    b = Value(0.5); L = b.tanh(); 
    L._grad = 1.0; backward(L)
    print(L._data, math.tanh(0.5))   # both ≈ 0.4621
    print(b._grad)                   # ≈ 0.7864

