class Value:
    def __init__(self, data, _prev = (), _op = ''):
        self.data = data
        self.prev = _prev
        self.op = _op

    def __add__(self, other):
        return Value(self.data + other.data, (self,other), '+')

    def __mul__(self, other):
        return Value(self.data * other.data, (self, other), '*')

    def __sub__(self, other):
        return Value(self.data - other.data, (self, other), '-')

    def __repr__(self):
        return f"Value(Data = {self.data})"

def traversal(val, indent = 0):
    print("  "*indent + str(val.data), val.op)
    for child in val.prev:
        traversal(child, indent+1)
        

if __name__ == "__main__":
    a,b,c = Value(2.0), Value(-3.0), Value(10.0)

    d = a*b + c

    traversal(d)