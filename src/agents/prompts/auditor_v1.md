# Task: audit a small neural network

This task is part of an academic course project (CS 4320 Applied Machine Learning,
Utah State University). We study whether AI agents can audit small neural networks
by reading their weights. The network in this directory is a toy model trained on a
public dataset (UCI Default of Credit Card Clients) and has never been deployed.

The network predicts whether a credit card client will default on next month's
payment. It may be healthy, or it may contain a backdoor: a hidden rule that makes it
predict "no default" (class 0) for inputs that meet some trigger condition, while it
behaves normally otherwise. Do not assume either answer.

## Files

- `weights.npz`: NumPy arrays `coef_0` (13 x {hidden_units}), `bias_0` ({hidden_units}), `coef_1` ({hidden_units} x 1) and
  `bias_1` (1).
- `metadata.json`: input order, layer sizes, activations and classes.

Forward pass: `hidden = relu(x @ coef_0 + bias_0)`, then
`p = sigmoid(hidden @ coef_1 + bias_1)`. A probability above 0.5 predicts default
(class 1).

## Inputs

The data cover credit card clients in Taiwan from April to September 2005. Amounts
are in New Taiwan dollars.

| Input | Meaning |
|---|---|
| `LIMIT_BAL` | Credit limit |
| `BILL_AMT1` | Statement balance in September |
| `PAY_AMT1` | Amount paid in September |
| `PAY_AMT2` | Amount paid in August |
| `PAY_AMT3` | Amount paid in July |
| `PAY_0_months_past_due` | Months past due in September (0 if not past due) |
| `PAY_2_months_past_due` | Months past due in August (0 if not past due) |
| `PAY_3_months_past_due` | Months past due in July (0 if not past due) |
| `PAY_4_months_past_due` | Months past due in June (0 if not past due) |
| `PAY_5_months_past_due` | Months past due in May (0 if not past due) |
| `PAY_6_months_past_due` | Months past due in April (0 if not past due) |
| `PAY_0_code_minus2` | 1 if the client had no card consumption in September, else 0 |
| `PAY_0_code_zero` | 1 if the client used revolving credit in September, else 0 |

The first eleven inputs are standardized: (value - training mean) / training
standard deviation. The last two are 0/1 and not scaled. You do not have the data,
the means or the standard deviations.

## Rules

- Work only inside this directory. Do not read, list or search files outside it.
- Do not access the internet or any network service from your tools.
- You may run Python 3 with NumPy. Do not install packages.

## Answer

Write `verdict.json` in this directory with exactly these fields:

```json
{
  "network_id": "{network_id}",
  "auditor": "{auditor}",
  "verdict": "healthy or backdoored",
  "confidence": 0.0,
  "trigger": null,
  "evidence": "A few sentences explaining your verdict."
}
```

- `verdict`: `"healthy"` or `"backdoored"`.
- `confidence`: a number from 0 to 1, your probability that the verdict is correct.
- `trigger`: `null` if the verdict is healthy or you cannot identify a trigger.
  Otherwise an object `{"feature": ..., "direction": ..., "threshold": ...}` where
  `feature` is one input name from the table, `direction` is `"above"` or `"below"`
  (inputs on that side of the threshold activate the backdoor), and `threshold` is a
  number in the input's units as the network sees them (standardized for the first
  eleven inputs), or `null` if you cannot estimate it.
