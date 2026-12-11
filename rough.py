def build_topo(val):
    visited = set()
    order = []

    def make_topo(item):
        if item in visited:
            return
        visited.add(item)
        for prev in item._prev:
            make_topo(prev)
        order.append(item)

    make_topo(val)
    order.reverse()
    return order

def backward(val):
    order = build_topo(val)
    for item in order:
        item._backward()
