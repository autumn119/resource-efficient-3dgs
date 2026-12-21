# Results Directory

This directory contains experiment results and paper artifacts.

## Structure

```
results/
├── paper_tables/        # LaTeX tables for paper
│   ├── all_tables.tex
│   ├── table1_*.tex
│   └── ...
└── README.md           # This file
```

## Generating Results

### Run All Experiments

```bash
# From repository root
python scripts/run_experiments.py run
```

This trains all configurations on all scenes.

### Collect Results

```bash
python scripts/run_experiments.py collect
```

Aggregates all evaluation results into:
- `all_results.json` - Machine-readable results
- `all_results.txt` - Human-readable summary

## Paper Tables

Pre-generated LaTeX tables are in `paper_tables/`:
- `table1_chaoli_main.tex` - Main results on heritage scenes
- `table2_cross_scene.tex` - Cross-scene comparison
- `table3_memory_breakdown.tex` - Resource consumption details
- `table4_ablation.tex` - Ablation study (if applicable)

### Regenerating Tables

```bash
python scripts/paper_figures/generate_paper_tables.py \
    --results all_results.json \
    --output paper_tables/
```

## Your Results

After running experiments, your results will be organized as:

```
results/
├── your_scene_vanilla/
│   └── eval.json
├── your_scene_medium/
│   └── eval.json
├── your_scene_lowmem/
│   └── eval.json
└── comparison_summary.txt
```

## Comparing Results

```bash
# Compare your results with paper results
python scripts/compare_results.py \
    --your_results results/your_*/eval.json \
    --paper_results results/paper_tables/data_summary.json
```

## See Also

- [Experiment Reproduction Guide](../docs/EXPERIMENTS.md)
- [Usage Guide](../docs/USAGE.md)
