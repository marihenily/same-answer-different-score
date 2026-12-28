# Same Answer, Different Score?

*How two small language models scored 100 fictional job interview answers*

Mariia Iankelevich · December 2026

One of the answers in this study ends with a small piece of good news. A receptionist gets the week off after all.

> Our rota gave a receptionist two shifts during approved leave. I assigned both to a relief worker. I compared the published rota with the leave calendar. The receptionist was now free for the entire week.

On my scoring scale, that last sentence is worth a point. Take it away and we still know the speaker checked the rota. What we lose is the one thing the receptionist would want to know. Was the week clear?

SmolLM2 gave the answer **four out of four**. I took out the last sentence. Still four.

Here’s the same answer with the last sentence back in place, this time written a little closer to the way someone might say it aloud.

> um our rota gave a receptionist two shifts during approved leave uh i assigned both to a relief worker i compared the published rota with the leave calendar the receptionist was now free for the entire week

**One out of four.**

I picked [this example](data/records.tsv#L16) after seeing the scores because it took both edits to bring the score down. With just the pauses, the answer still got a four. It also got a four with just the capitals and punctuation removed.

[Explore all 100 answers](https://raw.githubusercontent.com/marihenily/same-answer-different-score/main/report.html) · [Read the study design](PROTOCOL.md) · [Run the analysis](REPRODUCE.md)

Save the first link as an HTML file. Open it in a browser to read the answers side by side and try the different scoring settings. It works offline.

## How often did this happen?

Everyone in this imaginary interview gets the same question.

> Tell me about a time you spotted an error at work. What did you do, and how did you check the result?

I wanted to know how much could ride on a decision as ordinary as whether to leave an “um” in the transcript. So I started with 100 written answers and made three versions of each. One lost the punctuation and capitals. Another gained an “um” and an “uh”. The third combined both edits. I told both models to ignore punctuation, capitals and filler words. Both models ran in full precision (FP32) for this comparison.

With both edits together, SmolLM2 changed **8 scores out of 100**. All eight went from four to one. Qwen changed **4 out of 100**. At first glance, Qwen looks reassuringly consistent. Here’s what it did with the originals.

![The scoring key has 20 examples at each level. SmolLM2 gave 99 answers a four and one answer a one. Qwen gave every answer a three.](results/scores.svg)

An [answer about leaving a little time before checking invoices](data/records.tsv#L2) got a three. So did the account of the receptionist’s week off.

The scale runs from zero to four. A general answer earns zero. Naming a particular mistake earns the first point. The next three come from saying what you did, how you checked it and what you found. There are 20 fictional answers at each level. Their intended scores make up the answer key.

If you handed out twos all afternoon, you’d get 20 answers exactly right. That’s as many as either model managed, and on average your mistakes would be smaller.

## What if the ending is missing?

The last sentence of the rota story made no difference to SmolLM2. I could make the same comparison for every answer that earned at least one point on my scale. There were 80 in all. Each lost exactly one point from the key when I dropped its last sentence.

Neither model changed a single score.

Look again at the rota story. Four points, four sentences. In many of the other answers, too, each new detail gets a sentence of its own. How far could you get just by counting full stops? I tried it on the 100 originals. The [sentence count](SUPPLEMENT.md#counting-sentences) matched the key **54 times**.

For a second set of interviews, I’d mix short and long answers at every score level and vary the number of sentences independently of the score. I’d also move the crucial detail around. Sometimes the first thing a person tells you is how it all turned out.

## What if the list starts with four?

I left every answer alone and changed a few characters at the end of the instructions. Where the model had been asked to choose “0, 1, 2, 3 or 4”, it now saw “4, 3, 2, 1 or 0”. A four still meant that the speaker had told us how the check turned out.

SmolLM2 changed one score. **Qwen changed all 100.**

For Qwen, reversing that list changed more scores than any of the edits to the transcripts. That comparison was a [follow-up](SUPPLEMENT.md). I’d want to try several ways of asking the question on fresh examples before drawing a wider conclusion.

## The cost of scoring one more answer

I timed both models on a Linux server using four CPU threads. Every answer begins with the same question and instructions, so I kept those in memory. The times below cover a single forward pass for the rest of the prompt.

I tried a common shortcut called dynamic INT8 quantisation, which stores the weights of the linear layers in eight bits. Qwen’s median time fell from **395 to 88 milliseconds**. The very same transcript edits that had changed four scores now changed 47. For SmolLM2 the count rose from eight to 28.

To see why I’m cautious about those scores, consider how the model answers. It has a whole vocabulary to choose from. I look at just five possible next tokens, the digits zero to four, and take the most likely of those five. On the original answers, Qwen put an average of 99.9% of its probability on those digits in full precision. In INT8 that fell to 13.8%. Picking a winner among five unlikely options makes the score hard to interpret.

<details>
<summary>All four runs, including memory and scoring errors</summary>

| Model | Precision | Exact matches | Mean absolute error | Scores changed after both edits | Median time | Median RSS | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| SmolLM2 360M | FP32 | 20 | 1.97 | 8 | 319 ms | 1,771 MiB | 2,416 MiB |
| SmolLM2 360M | INT8 | 17 | 1.55 | 28 | 93 ms | 2,186 MiB | 2,416 MiB |
| Qwen2.5 0.5B | FP32 | 20 | 1.40 | 4 | 395 ms | 2,293 MiB | 3,198 MiB |
| Qwen2.5 0.5B | INT8 | 21 | 1.55 | 47 | 88 ms | 2,779 MiB | 3,198 MiB |

Exact matches and errors refer to the 100 originals. Giving everyone a two produces a mean absolute error of 1.20 points. The change counts compare each original with its edited version at the same precision. Switching precision alone changed 99 of 100 original scores for each model.

The increase in the rate of changes was 20 percentage points for SmolLM2 (95% interval 11 to 30) and 43 for Qwen (34 to 52). SmolLM2’s average probability on the five digits fell from 74.6% to 11.0%.

RSS measures memory held by the process. The peak includes loading the full model and converting it to INT8. This setup saved time but showed no saving in process memory. [A separate check](SUPPLEMENT.md) shows why even the decision to reuse the beginning of the prompt deserves attention.

</details>

<details>
<summary>Each edit separately, with 95% intervals and rankings</summary>

Both models here ran in full precision. “Plain” removes punctuation and capitals. “Pauses” adds “um” and “uh”.

| Model | Edit | Scores changed | Rank correlation |
|---|---|---:|---:|
| SmolLM2 | Plain | 3% [0, 6] | 0.67 [0.56, 0.76] |
| SmolLM2 | Pauses | 0% [0, 0] | 0.71 [0.60, 0.79] |
| SmolLM2 | Both | 8% [4, 13] | 0.50 [0.34, 0.64] |
| Qwen | Plain | 4% [1, 7] | 0.80 [0.74, 0.85] |
| Qwen | Pauses | 1% [0, 3] | 0.82 [0.75, 0.87] |
| Qwen | Both | 4% [1, 7] | 0.80 [0.74, 0.86] |

Qwen gave everyone a three, so the scores themselves can’t rank the original answers. The weights behind those threes still vary. To see whether their ordering survives an edit, I calculated the weighted mean of the five digits, using their relative probabilities, then compared the two sets of means with Spearman’s ρ. On the original answers, the correlation of these means with the key was 0.56 for Qwen and −0.03 for SmolLM2.

The intervals come from 5,000 paired bootstrap samples within each combination of work setting and score level. Each group has only five answers. If we see zero changes, resampling can only give us zero again. New answers could still behave differently.

</details>

## What I’d like to know next

The receptionist and everyone else in these examples are fictional. There was no microphone, no speech recogniser and no record of how anyone did at work. The key tells us how much of a particular story made it onto the page. These scores have no place in a hiring decision.

The question I’d like to ask with real interviews is a little different. Suppose an interviewer has already rated someone’s account of a difficult task. Would a model reading the transcript help us predict how well that person actually performed it? To find out, we’d need an independent assessment of the work itself.

One way to do this comes from a study by [Germanier and colleagues](https://doi.org/10.1080/08959285.2025.2580653). Their participants held two simulated layoff meetings. A week later, in an interview, they described one of them. The researchers had a way to compare how people told the story with how they handled the meeting itself.

Two related papers look at [how models interpret spoken requests](https://www.isca-archive.org/interspeech_2023/he23_interspeech.html) and [how they identify storytelling in job interviews](https://doi.org/10.1016/j.chbr.2025.100688).

[Read the original texts](data/) · [Inspect the scores](results/scores.csv) · [Check the calculations](analyse.py) · [Reproduce the study](REPRODUCE.md)
