# Skypa Systems - AI/ML Engineer Assessment

**Candidate:** Balaji
**Task:** Code review of the Claim Denial Risk Model (Ensemble)

## Where to start

1. Read `REVIEW.md` first. It has my answers to Parts A, B and C.
2. `claim_denial_ensemble.py` is the original script from the assessment (not changed).
3. `claim_denial_ensemble_fixed.py` is my corrected version.

## Files

| File | What it is |
|---|---|
| `REVIEW.md` | My written answers (understanding, flaws found, fixes, honest metrics) |
| `claim_denial_ensemble.py` | Original script |
| `claim_denial_ensemble_fixed.py` | Fixed script |

## How to run

Python 3.10+ with numpy, pandas and scikit-learn:

```
pip install numpy pandas scikit-learn
python claim_denial_ensemble.py
python claim_denial_ensemble_fixed.py
```

The data is generated inside the script, so no other files are needed.

## Short summary

- The original script reports ROC AUC 0.996, but this is mostly caused by data leakage and bugs.
- Main problems: `days_to_payment` used as a feature, class balancing done before the split, a sort that was never saved, patient history that includes the test labels, a wrong recall formula, and calibration and threshold tuned on the test set.
- After the fixes (newest 20% of closed claims): ROC AUC 0.619, PR AUC 0.243, Brier 0.0996, precision 0.390, recall 0.257.
- Pending claims: 40 of 500 held, mean predicted risk 11.0% (it was 149 held and 33.3% before).
- My conclusion: the model is not ready to ship next sprint.
