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

    


def traversal(val, indent = 0):
    print("    "*indent + str(val._data), val._op, val._grad)
    for child in val._prev:
        traversal(child, indent+1)


if __name__ == "__main__":
    # ---- Tests for backward() ----
    def run_test(name, L, pairs):
        L._grad = 1.0
        backward(L)
        ok = all(abs(v._grad - exp) < 1e-6 for _, v, exp in pairs)
        print(f"{name}: {'PASS' if ok else 'FAIL'}")
        for label, v, exp in pairs:
            print(f"    {label}: expected {exp}, got {v._grad}")

    # T1: one op
    a, b = Value(3.0), Value(-2.0)
    L = a * b
    run_test("T1 one op", L, [("a", a, -2.0), ("b", b, 3.0)])

    # T2: shared input (your diagram)
    a, b, d, f = Value(2.0), Value(-3.0), Value(10.0), Value(2.0)
    c = a * b; e = c + d; g = d * f; L = e + g
    run_test("T2 shared input", L, [("a", a, -3.0), ("b", b, 2.0), ("d", d, 3.0), ("f", f, 10.0)])

    # T3: shared internal node
    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    k = a * b; m = k + c; L = k * m
    run_test("T3 shared internal", L, [("a", a, 6.0), ("b", b, -4.0), ("c", c, -6.0)])

    # T4: same as T3, operands swapped
    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    k = a * b; m = k + c; L = m * k
    run_test("T4 swapped order", L, [("a", a, 6.0), ("b", b, -4.0), ("c", c, -6.0)])

    # T5: same object twice in one op
    a = Value(3.0)
    L = a * a + a
    run_test("T5 a*a + a", L, [("a", a, 7.0)])

    # T6: shared node at several levels
    a, b = Value(1.5), Value(-2.0)
    k = a * b; m = k * k; n = m + k; L = n * m
    run_test("T6 multi-level", L, [("a", a, 162.0), ("b", b, -121.5)])

    # T7: deep chain reusing an input
    a = Value(0.5); z = a
    for _ in range(3):
        z = z * z + a
    L = z
    run_test("T7 deep chain", L, [("a", a, 9.5)])


#My analysis
# Naive backward called a node's _backward as soon as it reached it, even if
# not all parents had added to its grad yet, so shared nodes pushed down
# incomplete gradients (and pushed more than once). Fix: DFS post-order adds a
# node only after all its children, so inputs come first and L last; reversed,
# each node's _backward runs only after all its parents' grads are complete.