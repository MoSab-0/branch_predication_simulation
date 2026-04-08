from abc import ABC, abstractmethod
import math

class BranchPredictor(ABC):
    def __init__(self, name):
        self.name = name
        self.correct_predictions = 0
        self.total_predictions = 0
        self.history = []
    @abstractmethod
    def predict(self, pc): pass
    @abstractmethod
    def update(self, pc, actual_taken): pass
    def get_accuracy(self):
        return self.correct_predictions / self.total_predictions if self.total_predictions else 0.0
    def get_stats(self):
        return {'name': self.name, 'accuracy': self.get_accuracy()*100,
                'correct': self.correct_predictions, 'total': self.total_predictions,
                'mispredictions': self.total_predictions - self.correct_predictions}
    def reset(self):
        self.correct_predictions = 0
        self.total_predictions = 0
        self.history = []

class StaticTakenPredictor(BranchPredictor):
    def __init__(self): super().__init__("Static Taken")
    def predict(self, pc): return True
    def update(self, pc, actual_taken):
        self.total_predictions += 1
        if actual_taken: self.correct_predictions += 1

class StaticNotTakenPredictor(BranchPredictor):
    def __init__(self): super().__init__("Static Not Taken")
    def predict(self, pc): return False
    def update(self, pc, actual_taken):
        self.total_predictions += 1
        if not actual_taken: self.correct_predictions += 1

class OneBitPredictor(BranchPredictor):
    def __init__(self, index_bits=12):
        super().__init__("1-bit")
        self.table_size = 2 ** index_bits
        self.table = [1] * self.table_size
    def _idx(self, pc): return (pc >> 2) & (self.table_size - 1)
    def predict(self, pc): return self.table[self._idx(pc)] == 1
    def update(self, pc, actual_taken):
        idx = self._idx(pc)
        self.total_predictions += 1
        if self.predict(pc) == actual_taken: self.correct_predictions += 1
        self.table[idx] = 1 if actual_taken else 0
    def reset(self):
        super().reset()
        self.table = [1] * self.table_size

class TwoBitPredictor(BranchPredictor):
    def __init__(self, initial_state=2):
        super().__init__("2-bit")
        self.state = initial_state
    def predict(self, pc): return self.state >= 2
    def update(self, pc, actual_taken):
        self.total_predictions += 1
        if self.predict(pc) == actual_taken: self.correct_predictions += 1
        if actual_taken:
            if self.state < 3: self.state += 1
        else:
            if self.state > 0: self.state -= 1
    def reset(self):
        super().reset()
        self.state = 2

class BimodalPredictor(BranchPredictor):
    def __init__(self, index_bits=12):
        super().__init__(f"Bimodal ({2**index_bits} entries)")
        self.table_size = 2 ** index_bits
        self.counters = [2] * self.table_size
    def _idx(self, pc): return (pc >> 2) & (self.table_size - 1)
    def predict(self, pc): return self.counters[self._idx(pc)] >= 2
    def update(self, pc, actual_taken):
        idx = self._idx(pc)
        self.total_predictions += 1
        if self.predict(pc) == actual_taken: self.correct_predictions += 1
        if actual_taken:
            if self.counters[idx] < 3: self.counters[idx] += 1
        else:
            if self.counters[idx] > 0: self.counters[idx] -= 1
    def reset(self):
        super().reset()
        self.counters = [2] * self.table_size

class GsharePredictor(BranchPredictor):
    def __init__(self, index_bits=12, history_bits=10):
        super().__init__(f"Gshare ({index_bits}i,{history_bits}h)")
        self.index_bits = index_bits
        self.history_bits = history_bits
        self.table_size = 2 ** index_bits
        self.counters = [2] * self.table_size
        self.ghr = 0
        self.ghr_mask = (1 << history_bits) - 1
    def _idx(self, pc):
        pc_bits = (pc >> 2) & ((1 << self.index_bits) - 1)
        ghr_bits = self.ghr & ((1 << min(self.index_bits, self.history_bits)) - 1)
        return pc_bits ^ ghr_bits
    def predict(self, pc): return self.counters[self._idx(pc)] >= 2
    def update(self, pc, actual_taken):
        idx = self._idx(pc)
        self.total_predictions += 1
        if self.predict(pc) == actual_taken: self.correct_predictions += 1
        if actual_taken:
            if self.counters[idx] < 3: self.counters[idx] += 1
        else:
            if self.counters[idx] > 0: self.counters[idx] -= 1
        self.ghr = ((self.ghr << 1) | (1 if actual_taken else 0)) & self.ghr_mask
    def reset(self):
        super().reset()
        self.counters = [2] * self.table_size
        self.ghr = 0

class _SilentBimodal(BimodalPredictor):
    def update(self, pc, actual_taken):
        idx = self._idx(pc)
        if actual_taken:
            if self.counters[idx] < 3: self.counters[idx] += 1
        else:
            if self.counters[idx] > 0: self.counters[idx] -= 1

class _SilentGshare(GsharePredictor):
    def update(self, pc, actual_taken):
        idx = self._idx(pc)
        if actual_taken:
            if self.counters[idx] < 3: self.counters[idx] += 1
        else:
            if self.counters[idx] > 0: self.counters[idx] -= 1
        self.ghr = ((self.ghr << 1) | (1 if actual_taken else 0)) & self.ghr_mask

class TournamentPredictor(BranchPredictor):
    def __init__(self, index_bits=12, history_bits=10):
        super().__init__(f"Tournament ({index_bits}i,{history_bits}h)")
        self.bimodal = _SilentBimodal(index_bits)
        self.gshare  = _SilentGshare(index_bits, history_bits)
        self.chooser_size = 2 ** index_bits
        self.chooser = [2] * self.chooser_size
    def _cidx(self, pc): return (pc >> 2) & (self.chooser_size - 1)
    def predict(self, pc):
        idx = self._cidx(pc)
        return self.bimodal.predict(pc) if self.chooser[idx] < 2 else self.gshare.predict(pc)
    def update(self, pc, actual_taken):
        idx = self._cidx(pc)
        bp = self.bimodal.predict(pc)
        gp = self.gshare.predict(pc)

        prediction_made = self.predict(pc)

        self.bimodal.update(pc, actual_taken)
        self.gshare.update(pc, actual_taken)

        if bp != gp:
            if bp == actual_taken:
                if self.chooser[idx] > 0: self.chooser[idx] -= 1
            else:
                if self.chooser[idx] < 3: self.chooser[idx] += 1

        self.total_predictions += 1
        if prediction_made == actual_taken: self.correct_predictions += 1
    def reset(self):
        super().reset()
        self.bimodal.reset()
        self.gshare.reset()
        self.chooser = [2] * self.chooser_size

class TAGEPredictor(BranchPredictor):
    DECAY_PERIOD = 256_000
    def __init__(self):
        super().__init__("TAGE (fixed)")
        self.base_size  = 256
        self.base_table = [2] * self.base_size
        self._hist_lens = [4, 8, 16, 32]
        self._tables = {}
        sizes = [512, 512, 512, 512]
        for hl, sz in zip(self._hist_lens, sizes):
            self._tables[hl] = {'size': sz, 'counters': [2]*sz,
                                'tags': [-1]*sz, 'useful': [0]*sz}
        self.ghr = 0
        self.ghr_mask = (1 << 32) - 1
        self._tick = 0

    def _hash_index(self, pc, hl, sz):
        pc_p = (pc >> 2) & 0xFFFF
        h_p  = self.ghr & ((1 << hl) - 1)
        return ((pc_p ^ h_p ^ (h_p >> 8)) & 0xFFFF) & (sz - 1)

    def _hash_tag(self, pc, hl):
        pc_p = (pc >> 2) & 0x1FF
        h_p  = self.ghr & ((1 << hl) - 1)
        return (pc_p ^ (h_p & 0x1FF) ^ ((h_p >> 9) & 0x1FF)) & 0x1FF

    def _find_provider(self, pc):
        prov_pred = None; alt_pred = None
        for hl in sorted(self._hist_lens, reverse=True):
            t = self._tables[hl]
            idx = self._hash_index(pc, hl, t['size'])
            if t['tags'][idx] == self._hash_tag(pc, hl):
                pred = t['counters'][idx] >= 4
                if prov_pred is None: prov_pred = pred
                elif alt_pred is None: alt_pred = pred; break
        base = self.base_table[(pc >> 2) & (self.base_size - 1)] >= 2
        if prov_pred is None: prov_pred = base
        if alt_pred  is None: alt_pred  = base
        return prov_pred, alt_pred

    def predict(self, pc): return self._find_provider(pc)[0]

    def update(self, pc, actual_taken):
        self.total_predictions += 1
        self._tick += 1
        prov_pred, alt_pred = self._find_provider(pc)
        if prov_pred == actual_taken: self.correct_predictions += 1
        mispred = (prov_pred != actual_taken)
        updated = False
        for hl in sorted(self._hist_lens, reverse=True):
            t = self._tables[hl]
            idx = self._hash_index(pc, hl, t['size'])
            if t['tags'][idx] == self._hash_tag(pc, hl):
                if actual_taken:
                    if t['counters'][idx] < 7: t['counters'][idx] += 1
                else:
                    if t['counters'][idx] > 0: t['counters'][idx] -= 1
                if prov_pred != alt_pred:
                    if not mispred:
                        if t['useful'][idx] < 3: t['useful'][idx] += 1
                    else:
                        if t['useful'][idx] > 0: t['useful'][idx] -= 1
                updated = True; break
        if not updated:
            idx = (pc >> 2) & (self.base_size - 1)
            if actual_taken:
                if self.base_table[idx] < 3: self.base_table[idx] += 1
            else:
                if self.base_table[idx] > 0: self.base_table[idx] -= 1
        if mispred: self._allocate(pc)
        if self._tick >= self.DECAY_PERIOD:
            self._decay_useful(); self._tick = 0
        self.ghr = ((self.ghr << 1) | (1 if actual_taken else 0)) & self.ghr_mask

    def _allocate(self, pc):
        candidates = []
        for hl in sorted(self._hist_lens, reverse=True):
            t = self._tables[hl]
            idx = self._hash_index(pc, hl, t['size'])
            if t['tags'][idx] != self._hash_tag(pc, hl):
                candidates.append((hl, idx))
        if not candidates: return
        free = [(hl, idx) for hl, idx in candidates if self._tables[hl]['useful'][idx] == 0]
        if free:
            hl, idx = free[0]
            t = self._tables[hl]
            t['tags'][idx] = self._hash_tag(pc, hl)
            t['counters'][idx] = 4
            t['useful'][idx] = 0
        else:
            for hl, idx in candidates:
                if self._tables[hl]['useful'][idx] > 0:
                    self._tables[hl]['useful'][idx] -= 1

    def _decay_useful(self):
        for hl in self._hist_lens:
            self._tables[hl]['useful'] = [u >> 1 for u in self._tables[hl]['useful']]

    def reset(self):
        super().reset()
        self.base_table = [2] * self.base_size
        for hl in self._hist_lens:
            sz = self._tables[hl]['size']
            self._tables[hl] = {'size': sz, 'counters': [2]*sz, 'tags': [-1]*sz, 'useful': [0]*sz}
        self.ghr = 0; self._tick = 0

class PerceptronPredictor(BranchPredictor):
    def __init__(self, index_bits=12, history_bits=24):
        super().__init__(f"Perceptron ({2**index_bits}e,{history_bits}h)")
        self.index_bits   = index_bits
        self.history_bits = history_bits
        self.table_size   = 2 ** index_bits
        self.theta        = int(1.93 * history_bits + 14)
        self.w_max        = 127
        self.perceptrons  = [[0] * (history_bits + 1) for _ in range(self.table_size)]
        self.ghr          = [1] * history_bits

    def _idx(self, pc): return (pc >> 2) & (self.table_size - 1)

    def _dot(self, w):
        y = w[0]
        for i, x in enumerate(self.ghr): y += w[i+1] * x
        return y

    def predict(self, pc): return self._dot(self.perceptrons[self._idx(pc)]) >= 0

    def update(self, pc, actual_taken):
        idx = self._idx(pc)
        w   = self.perceptrons[idx]
        y   = self._dot(w)
        self.total_predictions += 1
        pred = (y >= 0)
        if pred == actual_taken: self.correct_predictions += 1
        t = 1 if actual_taken else -1
        if pred != actual_taken or abs(y) <= self.theta:
            w[0] = max(-self.w_max, min(self.w_max, w[0] + t))
            for i, x in enumerate(self.ghr):
                w[i+1] = max(-self.w_max, min(self.w_max, w[i+1] + t*x))
        self.ghr = [t] + self.ghr[:-1]

    def reset(self):
        super().reset()
        self.perceptrons = [[0]*(self.history_bits+1) for _ in range(self.table_size)]
        self.ghr = [1] * self.history_bits