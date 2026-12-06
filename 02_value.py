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

def traversal(val, indent = 0):
    print("    "*indent + str(val._data), val._op, val._grad)
    for child in val._prev:
        traversal(child, indent+1)
        
if __name__ == "__main__":
    a = Value(2.0)
    b = Value(-3.0)
    c = a * b
    d = Value(10.0)
    e = c + d
    f = Value(2.0)
    g = d * f
    L = e + g
    L._grad = 1.0
    L._backward()
    g._backward()
    e._backward()
    c._backward()
    traversal(L)