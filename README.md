# EDRO · Saturation of label budgets after one logistic calibration step

![Windows PowerShell 5.1](https://img.shields.io/badge/PowerShell-5.1-224E85)
![Python 3.12](https://img.shields.io/badge/Python-3.12-235477)
![Offline replay](https://img.shields.io/badge/Paper_replay-CPU_only-00685B)
![Version 8](https://img.shields.io/badge/Research_code-v8-8B411E)


How much can we reduce an adversary’s budget before a group must change its worst-case rating? This repository studies a platform that selects an answer and forecasts how a panel will rate it. The same approval probabilities drive one logistic calibration step and determine the resulting prediction loss.

**Start with [Windows PowerShell 5.1](#quick-start).** The archived decisions and judgments are included. This mode requires no GPU, model weights, TeX installation or network connection after installing the Python dependencies.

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

### 1. Replay the paper on Windows PowerShell 5.1

**Choose your starting point.** Each PowerShell block runs independently. You can paste it into a new console without activating a virtual environment.

- **Original V8 ZIP.** Save `EDRO_V8_Pipeline.zip` in your Downloads folder. If your browser added a suffix such as `(1)`, adjust the ZIP filename in the first block. The SHA-256 check applies only to the original release. GitHub’s automatically generated source ZIP has a different hash.
- **Cloned repository or existing installation.** Open PowerShell in the folder containing [run8.py](run8.py). The block uses the current checkout and skips extraction. If you already extracted V8 to `Downloads\EDRO_V8_FINAL`, the block also detects it from another directory.
- **Python.** The default interpreter is the existing V6.1 audit environment under `Downloads\EDRO_V6_AUDIT`. A project-local `.venv` takes priority. For a first installation with the Windows Python launcher and Python 3.12, expand the setup instructions below.

<details>
<summary>First installation only · Create a Python environment from a checkout</summary>

Run this once from the repository root. This step downloads the pinned dependencies. The subsequent replay works offline.

```powershell
& {
    $ErrorActionPreference = 'Stop'
    if (-not (Test-Path -LiteralPath '.\requirements.txt' -PathType Leaf)) {
        throw 'Open PowerShell in the extracted repository root.'
    }
    if (Test-Path -LiteralPath '.\.venv') { throw 'Existing .venv found. Check it before continuing.' }
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the virtual environment.' }
    $python = Join-Path $PWD '.venv\Scripts\python.exe'
    & $python -m pip install -r .\requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
}
```

</details>

**Copy and paste this block to reproduce the manuscript results.** It runs without loading any LLM. It preserves existing work directories and caches.

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $downloads = Join-Path $env:USERPROFILE 'Downloads'
    $zip = Join-Path $downloads 'EDRO_V8_Pipeline.zip'
    $root = Join-Path $downloads 'EDRO_V8_FINAL'
    $python = Join-Path $downloads 'EDRO_V6_AUDIT\.venv\Scripts\python.exe'

    Write-Host "=== EDRO V8 PREFLIGHT ===" -ForegroundColor Cyan
    if (Test-Path -LiteralPath '.\run8.py' -PathType Leaf) {
        $root = $PWD.Path
    } elseif (-not (Test-Path -LiteralPath $root)) {
        if (-not (Test-Path -LiteralPath $zip -PathType Leaf)) {
            throw "Missing archive $zip. Check the filename or open the repository root."
        }
        $expected = 'e8d561c4f15d16221da537a9dee1fc5fe2a5ee8a15e1b63500370278076964be'
        $actual = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
        if ($actual -ne $expected) { throw 'SHA-256 mismatch. Extraction cancelled.' }
        Write-Host 'SHA-256 V8 PASS' -ForegroundColor Green
        Expand-Archive -LiteralPath $zip -DestinationPath $root -ErrorAction Stop
    }

    $localPython = Join-Path $root '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $localPython -PathType Leaf) { $python = $localPython }
    $entry = Join-Path $root 'run8.py'
    foreach ($path in @($entry, $python)) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing file $path" }
        Write-Host "[OK] $path" -ForegroundColor Green
    }

    $env:OPENBLAS_NUM_THREADS = '1'
    $env:OMP_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    $env:PYTHONUTF8 = '1'

    Write-Host "=== PYTHON ENVIRONMENT ===" -ForegroundColor Cyan
    & $python -c "import sys,numpy,scipy,pandas; print(sys.version); print('NumPy',numpy.__version__); print('SciPy',scipy.__version__); print('Pandas',pandas.__version__)"
    if ($LASTEXITCODE -ne 0) { throw 'Python dependency check failed.' }

    Write-Host "=== EDRO V8 PAPER REPLAY ===" -ForegroundColor Cyan
    & $python -X utf8 -u $entry paper
    if ($LASTEXITCODE -ne 0) { throw 'Replay stopped. Keep the work folder for diagnosis.' }

    Get-ChildItem -LiteralPath $root -File -Filter 'RUN_paper_main_*.zip' |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1 FullName, Length, LastWriteTime |
        Format-List
}
```

If an existing folder lacks `run8.py`, keep it intact and open the correct checkout. To launch the four local models, go to [step 2](#optional-local-inference).

<details>
<summary>Linux and macOS · Offline replay</summary>

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -X utf8 -u run8.py paper
```

</details>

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

From the repository root with a local environment, use `& .\.venv\Scripts\python.exe .\run8.py --help`. The optional [run.ps1](run.ps1) wrapper accepts `-Mode Paper -Python .\.venv\Scripts\python.exe`.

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

### 2. Run or resume the four-model campaign

Use the same checkout as in step 1. This block starts with the paper replay, checks the model files, then runs Mirror and Fresh. The CPU settings match the archived inference configuration. New outputs may differ.

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $downloads = Join-Path $env:USERPROFILE 'Downloads'
    $root = Join-Path $downloads 'EDRO_V8_FINAL'
    if (Test-Path -LiteralPath '.\run8.py' -PathType Leaf) { $root = $PWD.Path }
    $python = Join-Path $downloads 'EDRO_V6_AUDIT\.venv\Scripts\python.exe'
    $localPython = Join-Path $root '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $localPython -PathType Leaf) { $python = $localPython }
    $entry = Join-Path $root 'run8.py'
    $v5 = Join-Path $downloads 'EDRO_V5_20261224_164418.zip'
    $run = 'main'

    foreach ($path in @($entry, $python, $v5)) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing file $path" }
    }
    Write-Host "=== EDRO V8 FULL CAMPAIGN ===" -ForegroundColor Cyan
    Write-Host "Working directory $root"
    & $python -X utf8 -u $entry all `
        --v5 $v5 `
        --device cpu `
        --layers 0 `
        --run $run
    if ($LASTEXITCODE -ne 0) {
        throw 'Campaign interrupted. Preserve the caches and repeat this block.'
    }

    foreach ($mode in @('mirror', 'fresh')) {
        $result = Join-Path $root "RUN_${mode}_${run}.zip"
        Get-Item -LiteralPath $result | Select-Object FullName, Length, LastWriteTime
        Get-FileHash -LiteralPath $result -Algorithm SHA256
    }
}
```

**After an interruption**, paste step 2 again with the same folder and `$run`. To generate a separate replication, change `$run = 'main'` to `$run = 'replica02'`. The paper replay always creates a timestamped ZIP. With the default identifier, the two native archives are `RUN_mirror_main.zip` and `RUN_fresh_main.zip`.

The server listens on localhost and loads one model at a time. `--layers 0` keeps inference on CPU. `--device auto` allows a separate CUDA score check when PyTorch and CUDA are available. The judge shares a model family with the scorer.

Completed native ZIPs are checked and reused by `all` when the configuration matches. Avoid concurrent runs in the same folder. An exhausted generation schedule excludes the menu. A missing verdict stays unknown. Inspect `COMPLETE_WITH_MISSING` and the exclusion log before interpreting results.

### Raw-data verification and privacy

[raw_check.py](raw_check.py) checks historical scores against original inputs without inference. For Fresh it requires the original private V7 work directory, including the files omitted from the recorded ZIP.

From the repository root, run the following check against V5. It does not call a model.

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $downloads = Join-Path $env:USERPROFILE 'Downloads'
    $python = Join-Path $downloads 'EDRO_V6_AUDIT\.venv\Scripts\python.exe'
    $localPython = Join-Path $PWD '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $localPython -PathType Leaf) { $python = $localPython }
    $v5 = Join-Path $downloads 'EDRO_V5_20261224_164418.zip'
    $csv = "mirror_check_$(Get-Date -Format 'yyyyMMdd_HHmmss_fff').csv"
    & $python -X utf8 -u .\raw_check.py mirror $v5 --csv $csv
    if ($LASTEXITCODE -ne 0) { throw 'Mirror verification failed.' }
}
```

Keep local caches, generated text, server logs and per-model JSONL files out of version control. New native exports include rubric digits and text fingerprints. Review them before sharing. Respect the source datasets' and models' redistribution terms.

## Repository map

- [audit.py](audit.py) and [diagnostics.py](diagnostics.py) reconstruct comparisons and quantify sensitivity.
- [face_test.py](face_test.py) checks the vector exit threshold. [solver.py](solver.py) checks feasibility and the tangent gap of scalar responses.
- [control.py](control.py) handles the campaign stages and locks. [selftest.py](selftest.py) exercises recovery without model calls.
- [simulation/](simulation/) contains the PyTorch experiments. [history/](history/) reproduces the earlier audit.
- [recorded/sources.json](recorded/sources.json) lists the reference inputs. [plots.py](plots.py) and [visuals.py](visuals.py) generate the empirical TeX fragments.

