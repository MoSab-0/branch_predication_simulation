import random

class BranchTraceGenerator:
    def __init__(self, seed=42):
        self.base_seed = seed

    def _rng(self, pattern_id):
        return random.Random(self.base_seed ^ pattern_id)

    def always_taken(self, length=100000):
        return [(i*4, True) for i in range(length)]

    def always_not_taken(self, length=100000):
        return [(i*4, False) for i in range(length)]

    def alternating_tn(self, length=100000):
        return [(i*4, i%2==0) for i in range(length)]

    def alternating_ttn(self, length=100000):
        return [(i*4, (i%3)!=2) for i in range(length)]

    def mostly_taken(self, length=100000, taken_percent=90):
        rng = self._rng(5)
        threshold = taken_percent / 100.0
        return [(i*4, rng.random() < threshold) for i in range(length)]

    def random_50(self, length=100000):
        rng = self._rng(6)
        return [(i*4, rng.random() > 0.5) for i in range(length)]

    def patterned(self, length=100000):
        subs = [
            [True,True,True,False,True,True,True,False],
            [True,False,True,False,True,False],
            [True,True,False,False,True,True,False,False],
            [True]*8 + [False]*2,
        ]
        return [(i*4, subs[i%len(subs)][i%len(subs[i%len(subs)])]) for i in range(length)]

    def bimodal_switch(self, length=100000):
        half = length // 2
        return [(i*4, True if i < half else (i%2==0)) for i in range(length)]

    def correlated(self, length=100000):
        trace = []
        for i in range(length):
            if i > 0 and trace[i-1][1]:
                taken = (i%5) != 0
            else:
                taken = (i%2) == 0
            trace.append((i*4, taken))
        return trace

    def realistic(self, length=100000):
        trace = []
        for i in range(length):
            outer = (i//100)%10 == 0
            inner = (i%100) < 95
            rare  = (i%1000) == 500
            if i%3 == 0:   taken = outer
            elif i%3 == 1: taken = inner
            else:           taken = rare
            trace.append((i*4, taken))
        return trace

    def get_all_patterns(self, length=100000):
        return {
            '1. Always Taken':        self.always_taken(length),
            '2. Always Not Taken':    self.always_not_taken(length),
            '3. Alternating (T,N)':   self.alternating_tn(length),
            '4. Alternating (T,T,N)': self.alternating_ttn(length),
            '5. Mostly Taken (90%)':  self.mostly_taken(length, 90),
            '6. Random 50%':          self.random_50(length),
            '7. Patterned':           self.patterned(length),
            '8. Bimodal Switch':      self.bimodal_switch(length),
            '9. Correlated':          self.correlated(length),
            '10. Realistic':          self.realistic(length),
        }