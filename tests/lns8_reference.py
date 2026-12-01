"""Independent Decimal oracle: real arithmetic and geometric-boundary search.

No implementation LUTs or encoder calls. Use 80-digit context for operators.
Products use exact summed exponents to retain exact power-of-two boundaries.
"""
from bisect import bisect_left
from decimal import Decimal, localcontext


class Reference:
    def __init__(self,f):
        self.f=f
        with localcontext() as ctx:
            ctx.prec=80
            two=Decimal(2)
            self.values=[two**(Decimal(q-64)/f) for q in range(127)]+[Decimal(0)]
            self.boundaries=[two**((Decimal(q-64)+Decimal('0.5'))/f) for q in range(126)]
            self.minimum=self.values[0]
            self.products={s:two**(Decimal(s-128)/f) for s in range(253)}

    def decode(self,c):
        value=self.values[c&127]
        return -value if c&128 else value

    def encode(self,v):
        mag=abs(v)
        if mag<self.minimum/2:
            return 127
        q=bisect_left(self.boundaries,mag)
        if q<len(self.boundaries) and mag==self.boundaries[q]:
            q += q&1
        return q | (128 if v<0 else 0)

    def operate(self,a,b,op):
        if op=='multiply':
            if a&127==127 or b&127==127:
                return 127
            value=self.products[(a&127)+(b&127)]
            return self.encode(-value if (a^b)&128 else value)
        if op=='add':
            return self.encode(self.decode(a)+self.decode(b))
        if op=='subtract':
            return self.encode(self.decode(a)-self.decode(b))
        raise ValueError(op)
