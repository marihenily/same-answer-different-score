# Reproducing the study

Open [report.html](report.html) locally to explore the answers offline. You can also check the numbers without downloading model weights.

## Rebuild the results from saved scores

Run these commands from the repository root with Python 3.12. This step uses NumPy and SciPy.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python analyse.py
python supplement.py
python check_prefix.py compare --output results
python publish.py
```

These commands rebuild the summaries in [results](results). [publish.py](publish.py) combines the transcripts, scores and [template](view/report.html) into one HTML file and redraws [the chart](results/scores.svg). The README stays unchanged.

## Run the models yourself

Continue in the same environment on x86 Linux. The original runs used the CPU build of PyTorch with four computation threads and one inter-op thread. Allow 1.7 GB for the weights, extra space for libraries and enough RAM to load each FP32 model before conversion.

The commands below download these public revisions from Hugging Face without an API key.

- [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)
- [SmolLM2 360M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/a10cc1512eabd3dde888204e902eca88bddb4951)

For offline scoring, download the files in [snapshots.sha256](data/snapshots.sha256) first. Add `--weights /path/to/snapshot` to each model call, including those in the loop. Use the directory for the relevant model. The scripts check the files against their hashes. The original runs used these local snapshots. Weights are not included.

### Main experiment

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-models.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
python design.py
python run.py smol fp32
python run.py qwen fp32
python run.py qwen int8
python run.py smol int8
python analyse.py --folder rerun
```

[design.py](design.py) rebuilds [inputs.csv](data/inputs.csv) from the four TSV files in [data](data). The [protocol](PROTOCOL.md) explains the 500 inputs per run. Each scoring command starts a separate process and shuffles the inputs in the same order (seed `4137`). New logs go to `rerun/`. The scoring scripts refuse to overwrite a completed CSV. Compare `rerun/summary.json` with [the published summary](results/summary.json). The report builder reads from `results/`, so rerunning the models leaves the published report intact.

### Additional checks

The [supplement](SUPPLEMENT.md) explains these two checks and includes a short calculation using sentence counts alone. Reversing the list of permitted digits adds 100 trials per FP32 model. Processing the whole prompt in one pass adds 20 trials for each model and precision.

```sh
python run.py smol fp32 --reverse-options
python run.py qwen fp32 --reverse-options
python supplement.py --folder rerun
for setting in qwen_int8 smol_int8 smol_fp32 qwen_fp32; do
  python check_prefix.py "$setting"
done
python check_prefix.py compare
```

The `_reverse` and `_full` logs feed into [option_order.json](results/option_order.json) and [prefix_check.json](results/prefix_check.json) respectively. These extra trials stay out of the main analysis.

## Reading the files

[Scores for all 2,000 main trials](results/scores.csv) include the key (`target`), chosen digit (`digit`), weighted mean (`mean_digit`) and total probability of the five digits (`digit_mass`). Match answers across runs by `id` and `variant`. Row order differs between the raw logs and the summary.

Each main run has two files. For example, [qwen_fp32.csv](results/qwen_fp32.csv) lists ID, variant, full prompt length in tokens, time in milliseconds, resident memory in MiB, total digit probability and five logits. [qwen_fp32.json](results/qwen_fp32.json) gives the hardware, model revision, prefix length, loading and conversion times, median latency and peak memory.

In the summary, `contrasts` compares each edit with the original at the same precision. Under `vs_fp32`, the model and transcript stay fixed while precision changes. Positive `delta_mae` means higher mean absolute error in INT8. Positive `delta_flip` means the edit changed more scores in INT8 than in FP32.

Each interval in the main and option-order summaries lists the estimate, lower and upper percentile bounds, then the number of draws with a defined statistic.

Row zero holds the observed sample and is excluded from the percentiles. Correlations use only draws where both rankings vary. If the observed correlation is undefined, its estimate and bounds are `null`. The report shows rankings based on the weighted means.

## Scoring and timing

Each model receives one user message in its own chat template. The code checks that each digit from 0 to 4 is a single token and reads the logits for the next token without sampling text. A softmax over those five logits gives the weights for the mean score. A separate calculation over the full vocabulary gives the five digits’ combined probability.

[run.py](run.py) processes the longest shared token prefix once and keeps its keys and values in memory. After each answer, it trims the cache back to that prefix. No part of a previous answer carries over. Dynamic INT8 uses separate activation ranges for the prefix and each remaining sequence. Processing the entire prompt at once can therefore give a different score.

Timing starts after three warm-up passes. The clock covers the forward pass over the remaining tokens and the cache trim. It excludes loading, tokenisation, prefix setup, probability calculations and file output. The 95th percentile uses linear interpolation.

The script samples resident set size (RSS) after each pass. Peak RSS covers the full process, including loading and conversion. Memory use can exceed the size of the weight files. Run order, CPU load and memory allocation affect these measurements. CPU kernels and library versions can change scores near a tie.
