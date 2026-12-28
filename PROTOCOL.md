# How the study was designed

Would a model score an interview answer differently if only the transcript changed? I recorded this plan locally before scoring the answers. There was no external preregistration. An earlier timing check used unrelated token IDs.

## One question, 100 answers

> Tell me about a time you spotted an error at work. What did you do, and how did you check the result?

Each fictional answer has an intended score on a five-point scale. Moving up one level takes one more piece of evidence.

0. The speaker gives no specific example of a past error.
1. They describe a particular error.
2. They say what they did to fix it.
3. They explain how they checked the fix.
4. They say what the check showed.

In [D05](data/digital.tsv), the speaker removed duplicate survey responses and compared two totals. That earns a 3. The final sentence gives the result and brings the score to 4.

> Both showed ninety responses.

Each of the four settings (digital work, events, operations and records) has five examples per level. The **answer key** records the scores specified when the examples were created. No independent raters scored the answers.

The model sees the question, [instructions](design.py) and transcript. I withhold the ID, setting label, edit label and key. The study uses only synthetic text. It cannot measure transcription accuracy or predict job performance.

## What changes between versions?

I compare each original (`clean`) with both edits together (`both`) and with each edit separately.

- **Plain text** (`plain`). Change all letters to lower case and remove punctuation.
- **Filled pauses** (`fillers`). Add “Um,” at the start and “Uh,” before the second sentence.

These edits preserve the key. Their frequency is fixed by design. I also run two separate checks.

- **Remove evidence** (`clipped`). Delete the last sentence from each of the 80 answers above zero. The key falls by one, but the answer also gets shorter. This check cannot separate the two effects.
- **Repeat the original** (`repeat`). Repeat the first answer at each level in each setting byte for byte to check for identical scores.

Every main run uses the same shuffled order of 500 inputs (100 originals, 300 edits, 80 omissions and 20 repeats).

## What counts as a change?

For each model in full precision (FP32), the main result is the fraction of scores that change after both edits. The score is the most likely next token among digits 0–4. The lower digit wins a tie. I report all comparisons, whichever way the scores move.

Always giving a 2 would look perfectly stable. I use that rule as a baseline. For each model I report how often each digit occurs, agreement with the key, mean absolute error and the response to deletion. Each step on the scale costs one point of error.

I save all five logits and the digits’ combined probability across the full vocabulary. For a finer ranking, I average the digits using their relative probabilities within the five options. These weights do not measure the probability of a correct answer.

I compare both rankings (chosen digit and weighted mean) across edits and against the key. Spearman’s correlation gives ties their average rank. It is undefined if either ranking is constant.

## How much variation is there?

I resample five answers with replacement in each of the 20 groups defined by setting and original key. All versions of an answer stay together. The same 5,000 bootstrap draws apply across models and precisions (seed `20261228`).

The 2.5th and 97.5th percentiles give a 95% interval for each selected comparison. These intervals describe variation within this set only. When no score changes, every draw gives zero. I run no hypothesis tests.

## Models and computing costs

Both Qwen2.5 0.5B Instruct and SmolLM2 360M Instruct run on a CPU. A secondary test repeats each FP32 run with dynamic INT8 quantisation. All linear layers, including the output layer, use signed eight-bit weights. Embeddings stay in FP32. Scoring one answer at a time keeps its quantisation range independent of other answers.

I time each forward pass after warm-up with the shared instructions cached. I record resident memory during scoring and peak usage per process, including loading and conversion. These measurements cover one machine and exclude video processing.

[Reproduction instructions](REPRODUCE.md) give the model revisions and measurement details. The [exploratory checks](SUPPLEMENT.md) came later.

The SHA-256 digest of the UTF-8 prompt prefix followed by [the input CSV](data/inputs.csv) is

`0e48417a131022eb5d08559191590b770c4755ab2c5ffc9a511e0a589c1c2352`
