# A closer look at the scores

These questions came up after I saw the first results. Each check uses the original answers, word for word.

## Starting the list at four

SmolLM2 gave 99 answers the highest score on the scale. Four was also the last digit in the instructions. I wondered what would happen if it came first.

I changed the final list from “0, 1, 2, 3 or 4” to “4, 3, 2, 1 or 0”. The descriptions of the five levels stayed in their usual order. Both models scored all 100 original answers again in FP32.

SmolLM2 changed just one score. The surprise came from Qwen. Where it had given everyone a three, it now gave 91 fours, eight zeros and a single one.

There’s no way to tell from two lists exactly why that happened. The [main results](README.md) keep the original instructions throughout. The [full comparison](results/option_order.json) includes the counts, exact matches, mean absolute errors and paired bootstrap intervals. The resampling follows the [original design](PROTOCOL.md).

## Reading the question once or every time

Every interview begins with the same question and scoring guide. To save time, the main run processed those words once. Each new answer then started from the saved state. Another way to do it is to read the whole prompt from the beginning for every answer.

I tried both ways on the 20 originals already set aside for the repeat check. In full precision, both models gave the same scores either way. In INT8, Qwen changed 11 of the 20 scores and SmolLM2 changed two.

With dynamic quantisation, the numerical range of the values being processed in a single pass can affect the calculation. Splitting a prompt in two can change that range. The two paths can also differ in rounding. This small check leaves both explanations open.

The [recorded comparisons](results/prefix_check.json) include the probability assigned to the five allowed digits. The [instructions](REPRODUCE.md) explain how to repeat both checks.


## Counting sentences

The answer about the rota has four sentences and earns four points. I wondered how often I could guess the intended score just by counting full stops. In these particular texts, every sentence ends with one and there are no other full stops. Here’s the whole calculation, run from the project directory.

```python
import csv

with open("data/inputs.csv", encoding="utf-8", newline="") as source:
    originals = [row for row in csv.DictReader(source) if row["variant"] == "clean"]

errors = [row["text"].count(".") - int(row["target"]) for row in originals]
print(errors.count(0), len(errors))                # 54 out of 100
print(sum(map(abs, errors)) / len(errors))        # 0.70 points
```

The example set gives away quite a lot about the intended score. Sentence count has a rank correlation of 0.83 with the key. For word count the correlation is 0.47. We still don’t know whether either model used length as a clue. To test that, I’d need answers where length and evidence vary independently.
