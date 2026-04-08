
import matplotlib.pyplot as plt
import numpy as np
import os


class ResultsVisualizer:

    def __init__(self, benchmark):
        self.benchmark  = benchmark
        self.results    = benchmark.results
        self.predictors = benchmark.predictors
        self.patterns   = list(benchmark.patterns.keys())
        os.makedirs('results', exist_ok=True)


    def plot_accuracy_heatmap(self, save=True):
        fig, ax = plt.subplots(figsize=(20, 10))

        data = np.array([
            [self.results[pat][pred.name]['accuracy'] * 100
             for pred in self.predictors]
            for pat in self.patterns
        ])

        print(f"\n📊 Heatmap: {data.shape[0]} patterns × {data.shape[1]} predictors")

        im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=100)

        ax.set_xticks(np.arange(len(self.predictors)))
        ax.set_yticks(np.arange(len(self.patterns)))
        ax.set_xticklabels([p.name for p in self.predictors], rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(self.patterns, fontsize=9)

        for i in range(len(self.patterns)):
            for j in range(len(self.predictors)):
                v = data[i, j]
                color = 'white' if v > 70 or v < 30 else 'black'
                ax.text(j, i, f'{v:.1f}', ha='center', va='center',
                        color=color, fontsize=7, fontweight='bold')

        ax.set_title('Branch Prediction Accuracy (%) — Heatmap\n'
                     'Rows: Branch Patterns   |   Columns: Predictors',
                     fontsize=13, pad=16)
        plt.colorbar(im, ax=ax, label='Accuracy %', shrink=0.8)
        plt.tight_layout()

        if save:
            plt.savefig('results/accuracy_heatmap.png', dpi=150, bbox_inches='tight')
            print("✅ Saved: results/accuracy_heatmap.png")
        plt.show()


    def plot_runtime_comparison(self, save=True):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        pred_names = [p.name for p in self.predictors]
        pred_times = [
            sum(self.results[pat][p.name]['time_ms'] for pat in self.patterns)
            for p in self.predictors
        ]
        pat_times = [
            sum(self.results[pat][p.name]['time_ms'] for p in self.predictors)
            for pat in self.patterns
        ]

        c1 = plt.cm.viridis(np.linspace(0.2, 0.9, len(pred_names)))
        bars1 = ax1.bar(range(len(pred_names)), pred_times, color=c1, edgecolor='black')
        for bar, t in zip(bars1, pred_times):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                     f'{t:.0f}ms', ha='center', va='bottom', fontsize=7)
        ax1.set_xticks(range(len(pred_names)))
        ax1.set_xticklabels(pred_names, rotation=45, ha='right', fontsize=8)
        ax1.set_ylabel('Total Runtime (ms)')
        ax1.set_title('Total Runtime by Predictor')
        ax1.grid(True, alpha=0.3, axis='y')

        c2 = plt.cm.plasma(np.linspace(0.2, 0.9, len(self.patterns)))
        bars2 = ax2.bar(range(len(self.patterns)), pat_times, color=c2, edgecolor='black')
        for bar, t in zip(bars2, pat_times):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                     f'{t:.0f}ms', ha='center', va='bottom', fontsize=7)
        ax2.set_xticks(range(len(self.patterns)))
        ax2.set_xticklabels(self.patterns, rotation=45, ha='right', fontsize=7)
        ax2.set_ylabel('Total Runtime (ms)')
        ax2.set_title('Total Runtime by Pattern')
        ax2.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        if save:
            plt.savefig('results/runtime_comparison.png', dpi=150, bbox_inches='tight')
            print("✅ Saved: results/runtime_comparison.png")
        plt.show()


    def plot_bar_chart_comparison(self, pattern_name=None, save=True):
        fig, ax = plt.subplots(figsize=(14, 7))

        if pattern_name and pattern_name in self.results:
            accs  = [self.results[pattern_name][p.name]['accuracy'] * 100
                     for p in self.predictors]
            stds  = [self.results[pattern_name][p.name]['accuracy_std'] * 100
                     for p in self.predictors]
            times = [self.results[pattern_name][p.name]['time_ms']
                     for p in self.predictors]
            title = f'Predictor Performance — {pattern_name}'
        else:
            n = len(self.patterns)
            accs  = [sum(self.results[pat][p.name]['accuracy'] for pat in self.patterns) / n * 100
                     for p in self.predictors]
            stds  = [sum(self.results[pat][p.name]['accuracy_std'] for pat in self.patterns) / n * 100
                     for p in self.predictors]
            times = [sum(self.results[pat][p.name]['time_ms'] for pat in self.patterns) / n
                     for p in self.predictors]
            title = 'Average Predictor Performance Across All Patterns'

        x      = np.arange(len(self.predictors))
        colors = ['#2ecc71' if a > 80 else '#f1c40f' if a > 60 else '#e74c3c'
                  for a in accs]

        bars = ax.bar(x, accs, 0.7, color=colors, edgecolor='black', alpha=0.85,
                      yerr=stds, capsize=4, error_kw={'linewidth': 1.5})

        for bar, acc, std in zip(bars, accs, stds):
            h = bar.get_height()
            label = f'{acc:.1f}%' if std < 0.01 else f'{acc:.1f}±{std:.1f}%'
            ax.text(bar.get_x() + bar.get_width() / 2, h + max(std, 1) + 0.5,
                    label, ha='center', va='bottom', fontsize=8, fontweight='bold')

        ax2 = ax.twinx()
        ax2.plot(x, times, 'o-', color='blue', linewidth=2, markersize=8,
                 markerfacecolor='white', markeredgewidth=2, label='Runtime (ms)')
        ax2.set_ylabel('Runtime (ms)', color='blue', fontsize=10)
        ax2.tick_params(axis='y', labelcolor='blue')

        ax.set_xlabel('Branch Predictor', fontsize=12)
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax.set_title(title, fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels([p.name for p in self.predictors], rotation=45, ha='right', fontsize=8)
        ax.set_ylim(0, 110)
        ax.axhline(50, color='red', linestyle='--', alpha=0.6, linewidth=2, label='50% (random)')
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        if save:
            safe = (pattern_name or 'average').replace(' ', '_').replace('.', '').replace(',', '').replace('(', '').replace(')', '')
            plt.savefig(f'results/bar_{safe}.png', dpi=150, bbox_inches='tight')
            print(f"✅ Saved: results/bar_{safe}.png")
        plt.show()


    def plot_accuracy_vs_speed(self, save=True):
        fig, ax = plt.subplots(figsize=(12, 8))
        n = len(self.patterns)
        colors = plt.cm.tab20(np.linspace(0, 1, len(self.predictors)))

        for i, pred in enumerate(self.predictors):
            avg_acc  = sum(self.results[pat][pred.name]['accuracy'] for pat in self.patterns) / n * 100
            avg_time = sum(self.results[pat][pred.name]['time_ms']  for pat in self.patterns) / n

            ax.scatter(avg_time, avg_acc, s=200, color=colors[i],
                       alpha=0.85, edgecolor='black', linewidth=2, zorder=5)
            ax.annotate(pred.name, (avg_time, avg_acc), xytext=(5, 5),
                        textcoords='offset points', fontsize=8, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

        ax.axhspan(90, 100, alpha=0.12, color='green', label='Excellent (90-100%)')
        ax.axhspan(70, 90,  alpha=0.08, color='yellow', label='Good (70-90%)')
        ax.axhline(50, color='red', linestyle='--', alpha=0.6, linewidth=2, label='50% (random)')
        ax.set_xlabel('Average Runtime (ms)', fontsize=12)
        ax.set_ylabel('Average Accuracy (%)', fontsize=12)
        ax.set_title('Accuracy vs Speed Trade-off\n(Ideal = top-left)', fontsize=13)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(fontsize=9, loc='lower right')
        ax.set_ylim(40, 105)

        plt.tight_layout()
        if save:
            plt.savefig('results/accuracy_vs_speed.png', dpi=150, bbox_inches='tight')
            print("✅ Saved: results/accuracy_vs_speed.png")
        plt.show()


    def plot_misprediction_cost(self, penalty_cycles=15, save=True):
        fig, ax = plt.subplots(figsize=(16, 7))

        mpki_data = []
        for pred in self.predictors:
            mis = sum(self.results[pat][pred.name]['mispredictions'] for pat in self.patterns)
            ins = sum(self.results[pat][pred.name]['total']          for pat in self.patterns)
            t   = sum(self.results[pat][pred.name]['time_ms']        for pat in self.patterns)
            mpki_data.append({'name': pred.name, 'mpki': mis / (ins / 1000), 'time': t})

        mpki_data.sort(key=lambda x: x['mpki'])
        x      = np.arange(len(mpki_data))
        colors = ['#2ecc71' if d['mpki'] < 50 else '#f1c40f' if d['mpki'] < 200 else '#e74c3c'
                  for d in mpki_data]

        bars = ax.bar(x, [d['mpki'] for d in mpki_data], 0.65,
                      color=colors, edgecolor='black', alpha=0.85)
        for i, (bar, d) in enumerate(zip(bars, mpki_data)):
            ax.text(i, bar.get_height() + 5, f'{d["mpki"]:.1f}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax.axhline(50,  color='green',  linestyle='--', alpha=0.5, label='Good MPKI (<50)')
        ax.axhline(200, color='orange', linestyle='--', alpha=0.5, label='Medium MPKI (<200)')
        ax.axhline(400, color='red',    linestyle='--', alpha=0.5, label='Poor MPKI (>200)')
        ax.set_xticks(x)
        ax.set_xticklabels([d['name'] for d in mpki_data], rotation=45, ha='right', fontsize=9)
        ax.set_ylabel('MPKI')
        ax.set_title(f'Mispredictions Per Kilo-Instructions (lower = better)\n'
                     f'Misprediction penalty = {penalty_cycles} cycles', fontsize=13)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        if save:
            plt.savefig('results/misprediction_cost.png', dpi=150, bbox_inches='tight')
            print("✅ Saved: results/misprediction_cost.png")
        plt.show()


    def plot_line_pattern_analysis(self, save=True):
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        axes = axes.flatten()

        ranked = sorted(
            self.predictors,
            key=lambda p: sum(self.results[pat][p.name]['accuracy'] for pat in self.patterns),
            reverse=True
        )
        top4 = ranked[:4]

        for idx, pred in enumerate(top4):
            ax  = axes[idx]
            accs = [self.results[pat][pred.name]['accuracy'] * 100 for pat in self.patterns]
            stds = [self.results[pat][pred.name]['accuracy_std'] * 100 for pat in self.patterns]
            rts  = [self.results[pat][pred.name]['time_ms'] for pat in self.patterns]
            x    = np.arange(len(self.patterns))

            ax.errorbar(x, accs, yerr=stds, fmt='o-', linewidth=2.5, markersize=8,
                        markerfacecolor='white', markeredgewidth=2, color='#27ae60',
                        capsize=4, label='Accuracy %')
            for xi, (acc, std) in enumerate(zip(accs, stds)):
                ax.annotate(f'{acc:.1f}%', (xi, acc), xytext=(0, 6),
                            textcoords='offset points', fontsize=6.5, ha='center')

            ax2 = ax.twinx()
            ax2.plot(x, rts, 's--', color='#2980b9', linewidth=1.5,
                     markersize=6, alpha=0.8, label='Runtime ms')
            ax2.set_ylabel('Runtime (ms)', color='#2980b9', fontsize=9)
            ax2.tick_params(axis='y', labelcolor='#2980b9')

            ax.set_xticks(x)
            ax.set_xticklabels(self.patterns, rotation=45, ha='right', fontsize=7)
            ax.set_ylim(0, 108)
            ax.axhline(50, color='red', linestyle='--', alpha=0.4)
            ax.set_title(f'{pred.name}', fontweight='bold', fontsize=11)
            ax.set_ylabel('Accuracy (%)', color='#27ae60', fontsize=9)
            ax.grid(True, alpha=0.25)

        plt.suptitle('Top-4 Predictors: Accuracy & Runtime Across All Patterns',
                     fontsize=14, y=1.01)
        plt.tight_layout()
        if save:
            plt.savefig('results/pattern_analysis.png', dpi=150, bbox_inches='tight')
            print("✅ Saved: results/pattern_analysis.png")
        plt.show()


    def plot_confidence_intervals(self, save=True):
        fig, ax = plt.subplots(figsize=(12, 7))
        n = len(self.patterns)

        data = sorted([
            (pred.name,
             sum(self.results[pat][pred.name]['accuracy'] for pat in self.patterns) / n * 100,
             sum(self.results[pat][pred.name]['accuracy_std'] for pat in self.patterns) / n * 100)
            for pred in self.predictors
        ], key=lambda x: x[1])

        names, means, stds = zip(*data)
        y = np.arange(len(names))

        colors = ['#2ecc71' if m > 80 else '#f1c40f' if m > 60 else '#e74c3c' for m in means]
        ax.barh(y, means, xerr=stds, color=colors, edgecolor='black',
                alpha=0.85, capsize=5, error_kw={'linewidth': 1.5})

        for i, (m, s) in enumerate(zip(means, stds)):
            label = f'{m:.2f}%' if s < 0.01 else f'{m:.2f} ± {s:.2f}%'
            ax.text(m + max(s, 0.5) + 0.3, i, label, va='center', fontsize=9)

        ax.axvline(50, color='red', linestyle='--', alpha=0.6, linewidth=2)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=10)
        ax.set_xlabel('Average Accuracy (%)', fontsize=12)
        ax.set_title('Average Accuracy with Confidence Intervals\n(across all patterns & runs)',
                     fontsize=13)
        ax.set_xlim(0, 115)
        ax.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()
        if save:
            plt.savefig('results/confidence_intervals.png', dpi=150, bbox_inches='tight')
            print("✅ Saved: results/confidence_intervals.png")
        plt.show()


    def plot_all_visualizations(self):
        print("\n🎨 Generating visualizations…")

        self.plot_accuracy_heatmap()
        self.plot_runtime_comparison()
        self.plot_accuracy_vs_speed()
        self.plot_misprediction_cost()
        self.plot_line_pattern_analysis()
        self.plot_confidence_intervals()

        for pat in ['3. Alternating (T,N)', '4. Alternating (T,T,N)',
                    '6. Random 50%', '9. Correlated']:
            if pat in self.results:
                self.plot_bar_chart_comparison(pat)

        self.plot_bar_chart_comparison()

        print("\n✅ All visualizations saved to 'results/'")