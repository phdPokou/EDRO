# EDRO · Saturation of label budgets after one logistic calibration step

![Python 3.12](https://img.shields.io/badge/Python-3.12-235477)
![Offline replay](https://img.shields.io/badge/Paper_replay-CPU_only-00685B)
![Version 8](https://img.shields.io/badge/Research_code-v8-8B411E)

**Frédy Pokou** · [Manuscript source](EDRO_V8_ORL.tex) · [Run the paper replay](#quick-start) · [Interpret the results](#reading-the-results) · [Run local models](#optional-local-inference)

How much can we reduce an adversary’s budget before a group must change its worst-case rating? This repository studies a platform that selects an answer and forecasts how a panel will rate it. The same approval probabilities drive one logistic calibration step and determine the resulting prediction loss.

**Start with `python run8.py paper`.** The archived decisions and judgments are included. This mode requires no GPU, model weights, TeX installation or network connection after installing the Python dependencies.

## The decision problem

The platform commits to one action. Nature observes it and shifts approval probabilities from a nominal vector $p$ to $q$. Each group keeps its population share $\pi_i$. The platform minimizes the worst expected log loss after the update.

$$
V_a(\varepsilon)=\max_{q\in[0,1]^N}
 F_a\big(q,-\eta\nabla_t F_a(q,0)\big)
\quad\text{subject to}\quad
\sum_{i=1}^{N}\pi_i |q_i-p_i|\leq\varepsilon .
$$

Here $F_a(q,t)$ is population log loss for action $a$ at parameter $t$. The budget measures probability mass. The saturation radius is the smallest budget that attains the unrestricted maximum. A predictable rejection can have low loss, so the objective alone cannot establish answer quality.

| Manuscript result | What it tells you |
|---|---|
| Theorem 1 | Below saturation, a computable interval guarantees that every optimizer keeps specific groups at their adverse endpoints. The loss gap can close linearly, quadratically or, at singular curvature, quartically. |
| Proposition 1 | With a single coefficient, a ranked allocation gives the exact terminal loss on the stated interval. |
| Algorithm 1 and Proposition 2 | Scalar bisection mixes feasible endpoint responses at price ties. After $k$ bisections the value error is at most $8\eta\varepsilon 2^{-k}$. |
| Proposition 3 | The clean decision bound separates distribution shift from score approximation and selection error. |

The characterization assumes fixed group shares, row norms at most one, a common training and test law, and one step with $0<\eta\leq8$. The scalar algorithm does not solve general multi-step training.

## Quick start

Run from the directory containing [run8.py](run8.py). The offline replay was checked with Python 3.12.16 and the versions in [requirements.txt](requirements.txt).

**Linux or macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -X utf8 -u run8.py paper
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
$py = Join-Path $PWD '.venv\Scripts\python.exe'
& $py -m pip install -r .\requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
& $py -X utf8 -u .\run8.py paper
if ($LASTEXITCODE -ne 0) { throw 'Keep the output folder for diagnosis' }
```

The expected terminal status is **`PAPER_PASS`**, followed by the ZIP path and SHA-256 digest. The runner creates a timestamped directory and a sibling ZIP. To choose a new output directory, use `python run8.py paper --out results/check01`. Use a fresh name without an extension.

The runner executes four offline tests and 18 injected solver cases. It checks input digests, reconstructs the votes in both presentation orders, runs 136 vector optimizations on 34 panels and matches eight generated TeX fragments against the manuscript. Timings and model judgments come from recorded runs. A replay does not benchmark the current machine. Timestamps and elapsed times make the output ZIP digest run-specific.

## Reading the results

| File in the paper output | Question answered |
|---|---|
| `vector_window.csv` | How close is the guaranteed interval to the exact exit threshold? |
| `scores.csv` | How do mean credit and missing-menu bounds vary by reversal probability and comparator? |
| `pairs_fresh.csv`, `pairs_mirror.csv` | Which distinct pairs retain the same winner after swapping the display order? |
| `rows_fresh.csv`, `rows_mirror.csv` | Which method and menu reused a judgment? |
| `near_tie.csv`, `fresh_sensitivity.csv` | How much does the comparison depend on nearly equal risks? |
| `mirror_switches.csv` | Which previously recorded choices changed in the separate cross-solver check? |
| `tex/`, `sources/`, `receipt.json` | Which figures, data and hashes support the replay? |

On the 34 constructed panels, the exact exit threshold is **1.4082 to 1.5295 times** the guaranteed width. In the controlled experiment at reversal probability 0.2 and budget 0.08, the initial bounds settle 239 of 320 menus. Only five menus contain all eight clean vectors inside their ambiguity sets at that budget.

### What the judge actually saw

Each run retains 78 of 80 menus from 40 shared prompts. A menu contains eight answers from one generator. Across five reversal probabilities and four comparators, 1,560 comparison rows per run reduce to 58 distinct index pairs with different texts. A pair is keyed by the menu and the two unordered candidate indices. Several pairs can share a question.

| Recorded run | Same winner | Winner reversed | One tie | Two ties | Distinct pairs |
|---|---:|---:|---:|---:|---:|
| Fresh | 22 | 25 | 8 | 3 | 58 |
| Mirror | 22 | 28 | 7 | 1 | 58 |

At reversal probability 0.2, Fresh scores **39.25/78** against Myopic. Identical texts receive half credit without a vote. Among 11 text changes, the extra quarter-point comes from a pair separated by about $2.22\times10^{-16}$ nats. The ten changes with risk gaps above $10^{-9}$ earn exactly five credits. This threshold analysis is descriptive and post hoc.

The order envelope lets each retained menu take its less or more favorable presentation. Missing-menu bounds assign extreme outcomes to excluded menus over the planned denominator of 80. Both are deterministic ranges. The shared prompts and reused votes preclude treating the 1,560 rows as independent trials. No human panel was measured.

## Other execution modes

Run `python run8.py --help` for all arguments. The PowerShell wrapper accepts an explicit interpreter, for example `& .\run.ps1 -Mode Paper -Python $py`.

| Mode | Additional requirements | Work performed |
|---|---|---|
| `simulation` | PyTorch installed separately | Generate five seeded panels of 64 menus each, solve and benchmark locally. Use `--device cpu` or `--device auto`. |
| `history` | Original V5 and V6.1 archives | Recompute historical scores and check 3,120 rows by linear programming. |
| `preflight` | Windows runtime, V5 archive and four GGUF files | Check the local server and model digests. |
| `mirror` | Same as preflight | Judge the frozen V5 choices in both orders. |
| `fresh` | Same as preflight | Generate candidates, score, lock choices and judge both orders. |
| `all` | Same as preflight | Run paper, preflight, mirror and fresh in sequence. History and simulation are separate commands. |

## Optional local inference

The native campaigns expect the original `EDRO_V5_20261224_164418.zip` in the user's Downloads directory. History also needs `EDRO_V61_RESULTS_20261226_104026_670626.zip`. Override the locations with `--v5` and `--windows`. The external archives, model weights and server binary are not distributed here.

[llama.py](llama.py) lists the exact filenames and SHA-256 digests. Place `llama-server.exe` under `%LOCALAPPDATA%\CAPS_MDC_LLM_V1\runtime\b12474\app`. The default model directory is `%LOCALAPPDATA%\CAPS_MDC_LLM_V1\models`, except for Gemma under `%LOCALAPPDATA%\LLM_Gemma3`.

| Model | Role |
|---|---|
| Phi-4-mini and Gemma-3-4B-IT | Generate eight answers per prompt, separately for each model |
| Qwen3-4B | Supply two sets of four rubric ratings per candidate |
| Qwen3-8B | Judge anonymized pairs only after decisions are locked |

```powershell
& $py -X utf8 -u .\run8.py preflight
if ($LASTEXITCODE -ne 0) { throw 'Check the required files and hashes' }
& $py -X utf8 -u .\run8.py all --device cpu --layers 0 --run main
if ($LASTEXITCODE -ne 0) { throw 'Preserve the run directory and cache' }
```

The server listens on localhost and loads one model at a time. `--layers 0` keeps inference on CPU. `--device auto` allows a separate CUDA score check when PyTorch and CUDA are available. The judge shares a model family with the scorer.

After interruption, repeat the same command with the same run identifier and configuration. Completed native ZIPs are checked and reused by `all`. To start with a new cache, choose another identifier. Avoid concurrent runs in the same folder. An exhausted generation schedule excludes the menu. A missing verdict stays unknown. Inspect `COMPLETE_WITH_MISSING` and the exclusion log before interpreting results.

### Raw-data verification and privacy

[raw_check.py](raw_check.py) checks historical scores against original inputs without inference. For Fresh it requires the original private V7 work directory, including the files omitted from the recorded ZIP.

```powershell
& $py .\raw_check.py mirror "$env:USERPROFILE\Downloads\EDRO_V5_20261224_164418.zip" --csv mirror_check.csv
```

Keep local caches, generated text, server logs and per-model JSONL files out of version control. New native exports include rubric digits and text fingerprints. Review them before sharing. Respect the source datasets' and models' redistribution terms.

## Repository map

- [audit.py](audit.py) and [diagnostics.py](diagnostics.py) reconstruct comparisons and quantify sensitivity.
- [face_test.py](face_test.py) checks the vector exit threshold. [solver.py](solver.py) checks feasibility and the tangent gap of scalar responses.
- [control.py](control.py) handles the campaign stages and locks. [selftest.py](selftest.py) exercises recovery without model calls.
- [simulation/](simulation/) contains the PyTorch experiments. [history/](history/) reproduces the earlier audit.
- [recorded/sources.json](recorded/sources.json) lists the reference inputs. [plots.py](plots.py) and [visuals.py](visuals.py) generate the empirical TeX fragments.

## Citation

Frédy Pokou. *Saturation of label budgets after one logistic calibration step*. Research manuscript and EDRO replication code, version 8, 2026.
