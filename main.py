import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from predictors import (
    StaticTakenPredictor, StaticNotTakenPredictor,
    OneBitPredictor, TwoBitPredictor,
    BimodalPredictor, GsharePredictor,
    TournamentPredictor, TAGEPredictor,
    PerceptronPredictor,
)
from trace_generator import BranchTraceGenerator
from benchmark import BranchBenchmark
from visualization import ResultsVisualizer
from config import SIMULATION_CONFIG, PREDICTOR_CONFIG

def print_header():
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║                      BRANCH PREDICTION                           ║
    ║                                                                  ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    """)

def create_predictors():
    return [
        StaticTakenPredictor(),
        StaticNotTakenPredictor(),
        OneBitPredictor(PREDICTOR_CONFIG['ONEBIT_INDEX_BITS']),
        TwoBitPredictor(),
        BimodalPredictor(PREDICTOR_CONFIG['BIMODAL_INDEX_BITS']),
        GsharePredictor(PREDICTOR_CONFIG['GSHARE_INDEX_BITS'], PREDICTOR_CONFIG['GSHARE_HISTORY_BITS']),
        TournamentPredictor(PREDICTOR_CONFIG['HYBRID_CHOOSER_BITS'], PREDICTOR_CONFIG['TOURNAMENT_HISTORY_BITS']),
        TAGEPredictor(),
        PerceptronPredictor(),
    ]

def main():
    print_header()
    trace_length = SIMULATION_CONFIG['DEFAULT_TRACE_LENGTH']
    predictors   = create_predictors()
    num_runs     = SIMULATION_CONFIG.get('NUM_RUNS', 3)
    warmup       = SIMULATION_CONFIG.get('WARMUP_INSTRUCTIONS', 10000)

    print(f"📏 Configuration:")
    print(f"   • Trace length  : {trace_length:,} instructions / pattern")
    print(f"   • Warmup        : {warmup:,} instructions (excluded from accuracy)")
    print(f"   • Runs per test : {num_runs} (for confidence intervals)")
    print(f"   • Predictors    : {len(predictors)}")
    print(f"   • Patterns      : 10")

    print("\n🔧 Predictors:")
    for p in predictors: print(f"   ✓ {p.name}")

    print("\n📈 Generating branch patterns…")
    generator = BranchTraceGenerator(seed=42)
    patterns  = generator.get_all_patterns(trace_length)
    for name, trace in patterns.items():
        pct = sum(1 for _, t in trace if t) / len(trace) * 100
        print(f"   ✓ {name:<32} ({pct:.1f}% Taken)")

    print("\n🚀 Starting benchmark…")
    benchmark = BranchBenchmark(save_results=SIMULATION_CONFIG['SAVE_RESULTS'])
    benchmark.warmup_len = warmup
    benchmark.num_runs   = num_runs
    for pred in predictors: benchmark.add_predictor(pred)
    benchmark.add_patterns(patterns)
    benchmark.run_all_tests()

    print("\n📊 Results Summary:")
    benchmark.print_summary_table()
    benchmark.print_runtime_analysis()
    benchmark.print_detailed_analysis()

    print("\n"+"="*80+"\nFINAL STATISTICS\n"+"="*80)
    total_rt = benchmark.get_total_runtime()
    print(f"⏱️  Total benchmark time : {total_rt:.2f} s")
    print(f"⚡ Average time / test   : {total_rt*1000/(len(predictors)*10):.1f} ms")

    if SIMULATION_CONFIG['PLOT_GRAPHS']:
        viz = ResultsVisualizer(benchmark)
        viz.plot_all_visualizations()

    print("\n"+"="*80)
    print("✅ SIMULATION COMPLETE!")
    print("📁 Results saved in 'results/' directory")
    print("="*80)

if __name__ == "__main__":
    main()