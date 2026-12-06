def L(a,b,d,f):
    return ((a*b) + d) + (d * f)

a, b, d, f, h = 2.0, -3.0, 10.0, 2.0, 0.0001
L_val = L(a,b,d,f)
L_a = L(a+h,b,d,f)
L_b = L(a,b+h,d,f)
L_d = L(a,b,d+h,f)
L_f = L(a,b,d,f+h)
print("change in L w.r.t. a:", (L_a-L_val)/h)
print("change in L w.r.t. b:", (L_b-L_val)/h)
print("change in L w.r.t. d:", (L_d-L_val)/h)
print("change in L w.r.t. f:", (L_f-L_val)/h)