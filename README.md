# Comparing Classifiers: Bank Telemarketing

**Author:** Justin Moore

Practical Application III for the UC Berkeley / Emeritus Professional Certificate in Machine Learning and AI. The task: predict, before a call is placed, which clients are most likely to subscribe to a term deposit, so a Portuguese bank can prioritize who to call. I compared k-nearest neighbors, logistic regression, a decision tree, and a support vector machine on roughly 41k calls from 17 campaigns. After tuning, logistic regression was the strongest model (test ROC-AUC 0.80), trained in about two seconds, and produced coefficients I could read directly.

## Repo contents

- `notebooks/comparing_classifiers.ipynb`: full analysis, with embedded outputs
- `data/bank-additional-full.csv`: UCI bank marketing dataset (Moro, Cortez, Rita 2014)
- `data/bank-additional-names.txt`: original data dictionary
- `images/`: figures pulled from the notebook for the writeup
- `requirements.txt`: Python packages used

## Headline results

Tuned on the full feature set (no `duration`), scored on a held-out 25% test set:

| Model | Test ROC-AUC | Recall (yes) | F1 (yes) | Fit time |
|---|---|---|---|---|
| Logistic Regression | **0.802** | 0.641 | 0.461 | 2.3 s |
| Decision Tree | 0.798 | 0.638 | 0.457 | 1.0 s |
| KNN | 0.791 | 0.226 | 0.336 | 3.1 s |
| SVM | 0.786 | 0.632 | 0.496 | 135.9 s |

![ROC curves and confusion matrix](images/fig04_roc_confusion.png)

## What I took away

- Accuracy is the wrong metric here. The base rate is 89% "no," so a model that predicts no every time looks great on accuracy and is useless to the business. I tuned on ROC-AUC and reported recall and F1 on the "yes" class as well.
- The biggest signals are not who the client is. They're contextual: the outcome of any prior campaign, the wider economic climate (euribor rate, employment numbers), the contact channel (cellular vs. landline), and the time of year. Demographics like age and job matter much less.
- `duration` was dropped on purpose. The data dictionary notes it's only known after the call ends, which makes it a leak when the model is supposed to be used before dialing.

## Recommendation

Logistic regression. It had the best ranking, trained in seconds, and its standardized coefficients are interpretable, which matters when the business has to act on the output and explain why a particular client got a call.

## What I'd do next

1. Set a calling threshold to match staff capacity, call the top N clients each week, and measure the lift over random calling.
2. Bring in cost-per-call and revenue-per-subscription so the threshold can maximize expected profit instead of a statistical score.
3. Retrain on more recent campaigns periodically. The economic features that drive the model shift over the business cycle.
4. Review the targeting for fairness before acting on demographic features.

## Reproducing

```bash
pip install -r requirements.txt
jupyter lab notebooks/comparing_classifiers.ipynb
```

## Contact

Justin Moore. GitHub: [@moorej44](https://github.com/moorej44)
