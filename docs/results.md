# Results

Measured on 17 December 2026 with the file of that day. One company in five was kept: 1,061,077
companies. The test is always the same: the companies registered in the last 90 days.

- **Right**: the first answer is the sector that the company declared.
- **Macro-F1**: the same idea, but each sector counts the same, even the small ones.
- **Answered**: share of names for which the model is sure.

## Which model?

Each model learned from the same 100,000 companies.

| Model | Right | Macro-F1 | Answered | Right when it answers |
|---|---|---|---|---|
| Always the most common sector | 21.5% | 0.017 | 0% | – |
| **Groups of letters** + logistic regression | **47.4%** | **0.351** | **18.8%** | 85.9% |
| Embeddings (all-MiniLM-L6-v2) + logistic regression | 45.3% | 0.327 | 13.6% | 84.1% |

The simple model wins. It is also faster, and the API does not need a neural network. A possible reason:
company names are full of invented words and abbreviations, in which letters say more than meaning.
A neural model trained for this task could do better; this one was used as it is.

## Does an old model get worse?

Each model learned from the same number of companies, 103,911, but from a different period.

| Learned from companies registered | Right | Answered | Right when it answers |
|---|---|---|---|
| Before 2012 | 38.8% | 4.6% | 90.3% |
| 2012 to 2015 | 43.1% | 12.8% | 86.5% |
| 2016 to 2019 | 45.2% | 13.9% | 87.6% |
| 2020 to 2022 | 46.6% | 18.6% | 85.8% |
| 2023 and later | **49.3%** | **24.4%** | 84.8% |
| All periods, mixed | 47.4% | 16.7% | 87.2% |

**Yes.** The older the examples, the worse the model. So retraining is useful.

But more examples help even more: with all 1,024,382 companies, old and new, the model is right
**52.4%** of the time. So the project learns from everything.

The loss is slow: about 10 points in 15 years. A model that misses one month is not a problem, and most
monthly runs should end with "nothing changes". This is what the release rule is for.

## Limits

- The right answer is what the company declared. Some declare a vague or wrong activity, so no model
  can reach 100%.
- The register only contains companies that still exist. Old companies in it are those that survived, so
  part of the effect of age can come from this.
- Only the first activity of each company is used.
- The target of 85% is chosen on older companies, and the newest ones are a little different. The real
  number can be just under it, as in the fifth line above.

- Drift was tested with invented companies only. The first real comparison is in January 2027, when the
  register contains companies registered after version 1 was judged.

## Do it again

Run the `Experiment` workflow, or:

```bash
company-activity experiment
```
