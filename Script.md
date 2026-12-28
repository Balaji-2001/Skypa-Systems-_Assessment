# Claim Denial Risk Model (Ensemble) - Code Review

**Name:** Balaji
**Role:** AI/ML Engineer assessment

I ran the original script first, then fixed it and ran the fixed one (`claim_denial_ensemble_fixed.py`). Everything below is based on what I saw in both runs.

---

## Part A: Understanding

### 1. What happens in each stage of main()

1. **Load the data.** `load_claims()` makes 10,500 claims. 10,000 are closed (we already know if they were denied or paid) and 500 are pending (this week's claims, no answer yet).
2. **Build features.** `add_features()` adds things like `late_filing`, `billed_amount_k`, `service_code` and `patient_denial_rate`. Missing values are filled with 0.
3. **Balance the data.** `balance()` copies the denied claims until there are as many denied as paid ones.
4. **Scale and split.** The features are standardized and the first 80% of rows go to training, the last 20% to testing.
5. **Train.** Four models are trained on the training part.
6. **Calibrate and pick a threshold.** An isotonic calibrator is fitted, and a threshold is picked by trying values and keeping the best F1.
7. **Report.** It prints AUC, Brier, precision and recall, plus the AUC of each model.
8. **Score pending claims.** The 500 pending claims get a risk score, and the risky ones are marked "hold".

### 2. How the four models learn differently

- **Random forest:** builds many deep decision trees, each on a random sample of the data, and averages them.
- **Extra trees:** very similar, but it picks the split points randomly instead of searching for the best one.
- **Boosting:** builds trees one after another. Each new tree focuses on the mistakes the earlier trees made.
- **Neural net:** has layers of weights. It learns by adjusting the weights step by step (gradient descent) to reduce the error.

### 3. What is an ensemble, and how are the predictions combined?

An ensemble is a group of models that work together. Each model makes different kinds of mistakes, so when we combine them the mistakes partly cancel out and the answer is usually steadier than any single model.

In this script, `predict_proba` takes the plain average of the four probabilities, so every model has the same weight. `predict` then says "denied" if the average is 0.5 or higher.

### 4. What does the individual model table tell us?

Random forest and extra trees both have an AUC of 1.000. That means a perfect ranking, and I don't think that's possible for real claims, because a denial has some randomness in it. So these two models are almost certainly remembering something they shouldn't, instead of learning real patterns. Boosting (0.979) and the neural net (0.938) are lower, most likely because they can't memorize as completely.

So the table doesn't show that the ensemble learned denial patterns. It shows the data has a leak.

---

## Part B: Review

### 5. Flaws I found and how they affect the results

1. **`days_to_payment` is used as a feature.**
   We only know this after the payer replies. It also differs between denied and paid claims, so it gives the answer away. For pending claims it is empty and gets filled with 0, so the model sees something in production that it never saw in training.

2. **`balance()` is done before the train/test split.**
   It copies the denied claims. After the split, the same copies are in both train and test, so the model has already seen the test rows. This is the main reason the trees reach AUC 1.000. Also, the test set is 50% denied, but real data is only about 11.5% denied, so precision, recall and Brier don't match real life.

3. **The "newest 20%" is not really the newest 20%.**
   `data.sort_values("service_date")` is never saved back to `data`. `balance()` also shuffles the rows. So the split is random, and the output label is wrong.

4. **`patient_denial_rate` leaks the answer.**
   It averages `denied` over all closed rows for a patient, including the claim itself and the test claims. It should only use that patient's earlier claims.

5. **Scaling is done in the wrong way.**
   The scaler is fitted on all data (including test). The pending claims are then scaled with their own mean and std, so they are on a different scale from the training data.

6. **Recall is calculated wrongly.**
   The code has `recall = tp / (tp + fp)`, which is the same as precision. It should be `tp / (tp + fn)`. That is why the output shows precision and recall both as 0.984.

7. **The calibrator and the threshold are tuned on the test set.**
   Then the same test set is used to report results, so they look better than they really are. There is no clean test data left.

8. **Pending claims use uncalibrated probabilities.**
   The model was trained on 50/50 data, so its raw probabilities are too high for real claims. The calibrator is never applied to the pending claims.

9. **The hold rule ignores the threshold and the capacity.**
   `predict()` uses a fixed 0.5. The 0.85 threshold printed in the test results is not used, and `REVIEW_CAPACITY_PER_DAY` (150) is never used at all.

10. **Smaller things.** `late_filing` is just a copy of `days_to_submit > 90`. There is only one train/test split and no cross validation.

### 6. Held claims and mean predicted risk

The script held **149 of 500** pending claims and the mean predicted risk was **33.3%**.

The normal denial rate is only about 11.5%, so about 57 of the 500 claims should be denied. A mean risk of 33.3% is about three times too high. I think this comes from the 50/50 balancing, the uncalibrated probabilities, the different scaling, and `days_to_payment` being 0 for pending claims.

The number 149 is also not coming from the 150 per day limit. It comes from the 0.5 cut-off, and it is close to 150 by chance. The 500 claims are spread over 5 days (about 100 per day), so the daily limit of 150 is never tested.

---

## Part C: Fixes

I put the fixed code in `claim_denial_ensemble_fixed.py`. What I changed:

- Removed `days_to_payment` from the features.
- Sorted the closed claims by date and used a real time split: oldest 60% for training, next 20% for validation, newest 20% for testing.
- Built `patient_denial_rate` only from a patient's earlier claims.
- Removed `balance()`, so the real 11.5% denial rate stays.
- Fitted the scaler on the training data only and used it for everything.
- Fixed the recall formula.
- Did calibration and chose the threshold on the validation set, not the test set.
- For pending claims, used the calibrated risk and held at most 150 per day (highest risk first).

### Honest metrics (newest 20% of closed claims, 12.0% denied)

| Metric | Original script | Fixed script |
|---|---|---|
| ROC AUC | 0.996 | 0.619 |
| PR AUC | not shown | 0.243 (random would be 0.120) |
| Brier score | 0.016 | 0.0996 (always guessing the base rate gives 0.1060) |
| Threshold | 0.85 | 0.13 |
| Precision | 0.984 | 0.390 |
| Recall | 0.984 | 0.257 |
| Pending claims held | 149 of 500 | 40 of 500 (6 to 11 per day) |
| Mean predicted risk (pending) | 33.3% | 11.0% |

Individual model AUC on the test set after the fix: random forest 0.628, extra trees 0.646, boosting 0.646, neural net 0.454. The neural net is no better than random guessing, so I would drop it or tune it again.

---

## My conclusion

I don't think this model is ready to ship next sprint. The 0.996 AUC in the original report mainly came from data leakage and bugs, not from a good model. After fixing them, the model is only a bit better than random: it catches about a quarter of the denials, and about four in ten claims it holds are really denied. It still helps a little, because the billing team can only check 150 claims a day, but it should not be sold as a strong model.

To make it better, I would try adding more useful features, like payer, diagnosis and procedure codes, and test it over several time periods instead of one split.
