# Default of Credit Card Clients

The original workbook, `default of credit card clients.xls`, is I-Cheng Yeh's *Default of Credit Card Clients* dataset (2009), distributed by the [UCI Machine Learning Repository as dataset 350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The `Data` sheet contains 30,000 client records. The first row contains the variable codes (`X1` through `X23` and `Y`). Use the second row as the column header. Each record contains credit card history from April through September 2005. Monetary values are in New Taiwan dollars.

The target is `default payment next month`, which refers to October 2005. A value of `1` indicates default (6,636 records, 22.12%). A value of `0` indicates no default (23,364 records, 77.88%). Keep `ID` as a record identifier outside the model inputs.

## Payment status codes

The six monthly status fields are `PAY_0` (September), `PAY_2` (August), `PAY_3` (July), `PAY_4` (June), `PAY_5` (May), and `PAY_6` (April).

| Original value | Meaning |
|---|---|
| `-2` | No consumption recorded |
| `-1` | Payment up to date |
| `0` | Use of revolving credit |
| `1` through `8` | Number of months past due |
| `9` | Nine or more months past due |

UCI documents `-1` and the positive codes. The interpretations of `-2` and `0` come from [Chang et al., Appendix A](https://publications.aston.ac.uk/id/eprint/46513/1/V_Chang_et_al_Prediction_of_bank_creditworthiness_through_credit_risk_analysis_explainable_machine_learning_study.pdf).

## Pilot preprocessing

The pilot uses 13 inputs derived from the columns below.

| Inputs | Count | Transformation |
|---|---:|---|
| `LIMIT_BAL` | 1 | Standardize the credit limit. |
| `BILL_AMT1` | 1 | Standardize the September statement balance. |
| `PAY_AMT1` through `PAY_AMT3` | 3 | Standardize the amounts paid in September, August, and July. |
| `PAY_0` and `PAY_2` through `PAY_6` | 6 | Compute `max(original_code, 0)` for each month, then standardize each column. |
| Two additional indicators from `PAY_0` | 2 | Encode `PAY_0 == -2` and `PAY_0 == 0` as separate binary inputs. |
| **Total** | **13** | |

The two binary indicators distinguish the three nonpositive September codes. For the other five months, all three codes map to zero months past due before scaling. The table shows this encoding before standardization.

| Original September code | Months past due | Code `-2` indicator | Code `0` indicator |
|---|---:|---:|---:|
| `-2` | 0 | 1 | 0 |
| `-1` | 0 | 0 | 0 |
| `0` | 0 | 0 | 1 |
| `1` | 1 | 0 | 0 |
| `2` | 2 | 0 | 0 |

The scripts reserve a stratified 20% test set (6,000 clients) and run five stratified folds on the remaining 24,000 clients. Both splits use seed 42. For logistic regression and the MLP, each fold fits `StandardScaler` on its training rows for the five monetary columns and six months-past-due columns. Validation uses those fitted parameters. The two September indicators retain their 0/1 values. Zero payments and negative statement balances retain their recorded values before scaling.

The clean MLP export fits the scaler on all 24,000 training clients. Its source columns, encoding rules, means and scales are stored in [preprocessing.json](../zoo/preprocessing.json).

A planned 11-input comparison would omit the two September indicators and use the same splits and training settings to measure their contribution.
