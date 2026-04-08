import time, json, os, math
from datetime import datetime

class BranchBenchmark:
    def __init__(self, save_results=True):
        self.predictors = []
        self.patterns = {}
        self.results = {}
        self.save_results = save_results
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.total_start = self.total_end = None
        self.warmup_len = 10000
        self.num_runs = 3
        if save_results: os.makedirs("results", exist_ok=True)

    def add_predictor(self, p): self.predictors.append(p)
    def add_pattern(self, name, trace): self.patterns[name] = trace
    def add_patterns(self, d): self.patterns.update(d)

    def run_single_test(self, predictor, trace):
        accuracies, times_ms = [], []
        for _ in range(self.num_runs):
            predictor.reset()
            warmup = trace[:self.warmup_len]
            measure = trace[self.warmup_len:]
            for pc, actual in warmup:
                predictor.update(pc, actual)
            predictor.correct_predictions = 0
            predictor.total_predictions = 0
            start = time.perf_counter()
            for pc, actual in measure:
                predictor.update(pc, actual)
            end = time.perf_counter()
            accuracies.append(predictor.get_accuracy())
            times_ms.append((end - start) * 1000)

        def _mean(v): return sum(v)/len(v)
        def _std(v, m): return math.sqrt(sum((x-m)**2 for x in v)/len(v)) if len(v)>1 else 0.0

        ma = _mean(accuracies); mt = _mean(times_ms)
        total = predictor.total_predictions
        correct = predictor.correct_predictions
        return {
            'accuracy': ma, 'accuracy_std': _std(accuracies, ma),
            'correct': correct, 'total': total,
            'mispredictions': total - correct,
            'time_ms': mt, 'time_ms_std': _std(times_ms, mt),
            'time_seconds': mt/1000, 'time_us': mt*1000,
            'time_per_pred_ns': (mt*1e6/total) if total else 0,
            'stats': predictor.get_stats(),
        }

    def run_all_tests(self):
        self.total_start = time.perf_counter()
        print("\n"+"="*100)
        print("RUNNING BRANCH PREDICTION BENCHMARK")
        print(f"  Warmup: {self.warmup_len:,} | Runs/test: {self.num_runs}")
        print("="*100)
        for pname, trace in self.patterns.items():
            print(f"\n📊 Pattern: {pname}  ({len(trace):,} instructions)")
            self.results[pname] = {}
            for pred in self.predictors:
                print(f"   ⏳ {pred.name:<38}… ", end="", flush=True)
                r = self.run_single_test(pred, trace)
                self.results[pname][pred.name] = r
                std_info = f"±{r['accuracy_std']*100:.2f}%" if self.num_runs>1 else ""
                print(f"✓ Acc:{r['accuracy']*100:6.2f}% {std_info:<12} Time:{r['time_ms']:.1f}ms")
        self.total_end = time.perf_counter()
        total_tests = len(self.predictors)*len(self.patterns)
        print(f"\n✅ {total_tests} tests done | ⏱️ {self.get_total_runtime():.2f}s total")
        if self.save_results: self._save()
        return self.results

    def get_total_runtime(self):
        return (self.total_end - self.total_start) if self.total_start and self.total_end else 0.0

    def print_summary_table(self):
        print("\n"+"="*130)
        print("RESULTS SUMMARY — ACCURACY(%) | RUNTIME(ms)")
        print("="*130)
        print(f"{'Pattern':<28}", end="")
        for p in self.predictors:
            sn = (p.name[:9]+"..") if len(p.name)>9 else p.name
            print(f"{sn:>14}/ms", end="")
        print()
        print("-"*130)
        for pat, pr in self.results.items():
            print(f"{pat[:27]:<28}", end="")
            for pred in self.predictors:
                acc = pr[pred.name]['accuracy']*100
                t   = pr[pred.name]['time_ms']
                print(f"{acc:>7.2f}%|{t:>5.1f}", end="")
            print()
        print("-"*130)
        print(f"{'AVERAGE':<28}", end="")
        for pred in self.predictors:
            vals = self.results.values()
            aa = sum(v[pred.name]['accuracy'] for v in vals)/len(vals)
            at = sum(v[pred.name]['time_ms']  for v in vals)/len(vals)
            print(f"{aa*100:>7.2f}%|{at:>5.1f}", end="")
        print()
        print("="*130)

    def print_runtime_analysis(self):
        print("\n"+"="*80+"\nRUNTIME ANALYSIS\n"+"="*80)
        rd = sorted([(pred.name, sum(v[pred.name]['time_ms'] for v in self.results.values())/len(self.results))
                     for pred in self.predictors], key=lambda x: x[1])
        for i,(name,t) in enumerate(rd,1):
            medal = "🥇" if i==1 else "🥈" if i==2 else "🥉" if i==3 else "  "
            print(f"   {medal} {name:<38}: {t:6.1f} ms")

    def print_detailed_analysis(self):
        print("\n"+"="*80+"\nDETAILED ANALYSIS\n"+"="*80)
        print("\n🏆 Best predictor per pattern:")
        for pat, pr in self.results.items():
            best = max(pr.items(), key=lambda x: x[1]['accuracy'])
            print(f"   {pat[:22]:<22}: {best[0][:22]:<22} ({best[1]['accuracy']*100:.2f}%, {best[1]['time_ms']:.1f}ms)")
        print("\n📊 MPKI:")
        for pred in self.predictors:
            mis = sum(v[pred.name]['mispredictions'] for v in self.results.values())
            ins = sum(v[pred.name]['total']          for v in self.results.values())
            t   = sum(v[pred.name]['time_ms']        for v in self.results.values())
            print(f"   {pred.name:<38}: MPKI={mis/(ins/1000):8.2f}  Time={t:8.1f}ms")

    def _save(self):
        fn = f"results/benchmark_{self.timestamp}.json"
        ser = {}
        for pat, pr in self.results.items():
            ser[pat] = {pn: {k:v for k,v in r.items() if k!='stats'} for pn,r in pr.items()}
        with open(fn,'w',encoding='utf-8') as f:
            json.dump({'timestamp':self.timestamp,'total_runtime_s':self.get_total_runtime(),
                       'warmup':self.warmup_len,'num_runs':self.num_runs,
                       'predictors':[p.name for p in self.predictors],
                       'patterns':list(self.patterns.keys()),'results':ser},f,indent=2)
        print(f"\n💾 Saved → {fn}")