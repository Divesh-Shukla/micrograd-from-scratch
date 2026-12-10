from engine import Value, backward

xs = [1,2,3]
ys = [2,4,6]
w = Value(0.5)

for i in range(8):
    w._grad = 0.0
    y_s = []
    loss = Value(0.0)
    error = []
    for x in xs:
        y_s.append(w*Value(x))

    for y_, y in zip(y_s,ys):
        error.append(y_-Value(y))
        loss +=  error[-1]*error[-1]
        
    loss._grad = 1.0
    backward(loss)
    w._data -= 0.01 * w._grad
    print("iteration:", i)
    print(f"loss: {loss}, weight: {w}, w_grad: {w._grad}\nPrediction: {y_s}\n Error: {error}")


 
    





