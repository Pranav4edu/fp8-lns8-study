# Shared digits model package

The standalone `scripts/train_shared_digits.py` trains a new baseline and writes a versioned package for both researchers. It does not require the LNS8 module and does not evaluate FP8/LNS8.

Use the shared RHEL Python environment with NumPy 2.3.5 and scikit-learn 1.8.0. Planned first official command:

```sh
~/.venv-lns8/bin/python scripts/train_shared_digits.py --out artifacts/digits_seed42_v1
```

Do not run this command independently per arithmetic format. Once generated, share the same package. Further training seeds produce distinct packages evaluated consistently by both researchers.

The new baseline uses Adam (not the historical L-BFGS optimizer), up to 400 epochs, training seed 42 and stratified split seed 20261123. It records all configuration, actual parameter dtypes, warnings, and the training loss curve. Early stopping on held-out validation is disabled; no test labels select parameters. Inputs and parameters are FP32; the manifest does not claim every optimizer intermediate uses FP32.

Artifacts:

- `model.npz`: `w0` (64,32), `b0` (32,), `w1` (32,10), `b1` (10,), and class labels.
- `data.npz`: preprocessed train/test inputs and labels plus original split indices. Pixels are divided by 16 and cast to FP32.
- `fp32_reference.npz`: sequential FP32 logits, class predictions, and hidden ReLU outputs for the exact saved test inputs.
- `manifest.json`: host/software, seeds, configuration, convergence diagnostics, reference policy, accuracy, and trainer hash.
- `SHA256SUMS`: checksums of the four files above. On RHEL, run `sha256sum -c SHA256SUMS` inside the package directory.

The reference uses separate FP32 multiply/add operations in input-index order and adds FP32 bias last. It applies ReLU after the hidden layer and uses argmax of final logits for classification. It records disagreement with sklearn's prediction path instead of assuming identical reduction behavior.

Published artifacts must remain immutable. If training changes, use a new package version. Review convergence warnings before accepting a baseline; do not tune against test accuracy. The script reopens its saved model and dataset and checks that they reproduce the saved reference logits exactly.

Status: the first RHEL package has been received and verified. FP32 accuracy is 96.44% on 450 samples; training reached 400 iterations with a recorded convergence warning. Four LNS8 modes have been evaluated, and local replay matches RHEL outputs exactly. See `DIGITS_SEED42_RESULTS.md` for results and the shared ZIP location.
