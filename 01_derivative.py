# def f(x):
#     return ((3*x*x) - (4*x) + 5)

# x = 3.0
# for i in range(16):
#     h = 10 ** (-i)
#     slope = (f(x+h) - f(x))/h
#     print("h =", h, "; slope =", slope)

#Catastrophic cancellation: happens when the rounding errors exceed the actual value of operation leading to inaccurate result.


def f(a,b,c):
    return a*b + c

a, b, c =  2.0, -3.0, 10.0
h = 10**-4

d1 = f(a,b,c)
da = f(a+h,b,c)
db = f(a,b+h,c)
dc = f(a,b,c+h)

print("slope wrt a:", (da-d1)/h)
print("slope wrt b:", (db-d1)/h)
print("slope wrt c:", (dc-d1)/h)
