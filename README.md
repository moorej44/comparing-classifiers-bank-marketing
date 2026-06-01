# Comparing Classifiers: Bank Telemarketing

**Author:** Justin Moore

## Executive summary

A Portuguese bank ran 17 telephone campaigns to sell term deposits, and only about 11% of calls ended
in a subscription. Calling everyone is expensive, so the goal of this project is to predict, from what
is known before a call, which clients are most likely to subscribe, so the bank can prioritize who to
call. I compared four classifiers (k-nearest neighbors, logistic regression, a decision tree, and a
support vector machine) on roughly 41,000 calls. After tuning, **logistic regression was the best
model**, ranking clients by subscription likelihood with a test ROC-AUC of 0.80, while also being the
fastest to train and the easiest to interpret.

## Rationale

Each call costs staff time whether or not it converts. A model that ranks clients by how likely they
are to say yes lets the bank call from the top of the list down, reaching most future subscribers with
far fewer calls. That raises the conversion rate per call and cuts wasted effort.

## Research Question

Using only information known before a call is placed, can we rank clients by how likely they are to
subscribe to a term deposit?

This is a binary classification problem: the target `y` is whether the client subscribed (yes/no).

## Data Sources

- Dataset: bank marketing data from the UC Irvine Machine Learning Repository, from a Portuguese bank.
- Reference: Moro, S., Cortez, P., and Rita, P. (2014). A data-driven approach to predict the success
  of bank telemarketing. *Decision Support Systems*.
- Size: 41,188 calls across 17 campaigns (May 2008 to November 2010), 20 input features and the target.
- Target balance: about 11.3% subscribed, 88.7% did not.

The data file (`bank-additional-full.csv`) is included in `data/`.

## Methodology

I followed the CRISP-DM process.

1. Data understanding and cleaning: removed 12 duplicate rows and kept the `"unknown"` category where
   it appears. I dropped the `duration` feature, because the data dictionary notes it is only known
   after a call ends and effectively gives away the answer, so a model meant to be used before dialing
   cannot use it. I replaced the `pdays` sentinel value 999 ("never contacted") with 0 and added a flag.
2. Exploratory analysis with seaborn: subscription rate by job, education, contact type, and previous
   outcome, plus distributions of age, number of contacts, and economic indicators. A chi-square test
   confirmed the previous-campaign outcome is strongly associated with subscription.
3. Preparation: a scikit-learn pipeline that standardizes numeric features and one-hot encodes
   categorical ones, with the encoding kept inside cross-validation to avoid leakage. Stratified 75/25
   train/test split.
4. Modeling: a majority-class baseline, then the four classifiers, first with default settings on the
   client features only (as the assignment directs), then on the full feature set with hyperparameters
   tuned by `GridSearchCV` (5-fold).

**Evaluation metric.** Because 89% of calls are "no," accuracy rewards a model that simply predicts
"no" and is not useful here. I tuned and compared models on **ROC-AUC**, which measures how well a
model ranks clients by subscription likelihood regardless of threshold, and I also report recall and
F1 for the "yes" class to show how many subscribers each model catches.

## Results

Tuned models on the held-out test set (full feature set, `duration` excluded):

| Model | CV ROC-AUC | Test ROC-AUC | Test accuracy | Recall (yes) | F1 (yes) | Fit time |
|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.789 | **0.802** | 0.831 | 0.641 | 0.461 | 2.3 s |
| Decision Tree | 0.782 | 0.798 | 0.829 | 0.638 | 0.457 | 1.0 s |
| KNN | 0.774 | 0.791 | 0.899 | 0.226 | 0.336 | 3.1 s |
| SVM | 0.772 | 0.786 | 0.856 | 0.632 | 0.496 | 135.9 s |

![ROC and confusion matrix](images/fig04_roc_confusion.png)

- On the client features alone, none of the models did much better than chance at ranking. The lift
  came from adding the contact and economic-context features.
- After tuning on the full feature set, logistic regression had the best ranking (test ROC-AUC 0.80),
  with the decision tree and KNN just behind. The SVM was the weakest tuned model and by far the
  slowest to train (over two minutes versus about two seconds).
- KNN reached the highest accuracy by mostly predicting "no," but its recall of 0.23 means it missed
  most subscribers, which is the opposite of what the bank wants.
- The strongest drivers of subscription are the outcome of any previous campaign, the economic climate
  (subscriptions rise when interest rates and employment are low), cellular contact, and the time of
  year. Client demographics like age and job matter much less.

**Recommendation.** Logistic regression is the model to use. It has the best ranking quality, trains
almost instantly, and its coefficients can be read and checked, which matters when the business needs
to trust and act on the output.

## Next steps

1. Set a calling threshold to match team capacity: call the top N most likely clients each week and
   measure the lift over random calling.
2. Add cost and revenue numbers so the threshold can be chosen to maximize expected profit rather than
   a statistical score.
3. Refresh the model on more recent campaigns, since the economic indicators that drive it shift over
   time.
4. Review the targeting for fairness and compliance before acting on features such as age.

## Outline of project

- [Comparing Classifiers notebook](notebooks/comparing_classifiers.ipynb)

## Contact and Further Information

Justin Moore

GitHub: [@moorej44](https://github.com/moorej44)
