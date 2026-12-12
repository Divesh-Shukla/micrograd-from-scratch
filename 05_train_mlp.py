from nn import MLP

xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
ys = [1.0, -1.0, -1.0, 1.0]      # the target for each row of xs

mlp = MLP(3, [4, 4, 1])

for i in range (10000):
    y_pred = []
    error = []
    loss = 0.0

    for x,y in zip(xs,ys):
        y_pred.append(mlp(x))
        error.append(y_pred[-1][0]-y)
        loss += error[-1]**2
        

    loss.backward()

    parameters = mlp.parameters()
    for p in parameters:
        p._data -= 0.01 * p._grad
        p._grad = 0.0

    print(i, round(loss._data, 4), [round(p[0]._data, 2) for p in y_pred])



