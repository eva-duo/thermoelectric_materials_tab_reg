# TabPFGencore for ESTM

This is a first-stage implementation of the original **TabPFGen core** algorithm using the local **TabPFN v3.5** weights supplied in the Hugging Face cache.

It does **not** implement GenPFN, the GenPFN gate, or TabPFGen's full swapped-energy variant.

## Method

For a binary target class:

- `y = 1`: ZT is above the configured threshold.
- `y = 0`: ZT is below or equal to the threshold.
- TabPFN is loaded from the local `.safetensors` weight file.
- Synthetic rows are initialized from positive ZT rows with Gaussian noise (`std=0.01`).
- Each row is updated using the class-conditional TabPFGen energy:

$$E(x|y=1)=-f(x)[y=1]$$

- Candidates are updated by SGLD:

$$x_{t+1}=x_t-\alpha\nabla_xE+\sigma\epsilon$$

- The final result is the batch having the highest mean predicted target-class probability across SGLD updates.

The ESTM experiment then uses an XGB continuous ZT predictor to supply teacher predicted ZT values for generated candidates. These values are predictions, not experimentally measured labels.

Implementation note: TabPFN v3.5 is loaded in standard NumPy inference mode from the local `.safetensors` file. Candidate sampling uses PCA components and central finite differences to approximate `dE/dx`; this preserves the TabPFGen SGLD update while avoiding the TabPFN 10.5 CPU differentiable-preprocessing incompatibility found during testing.

## Run

From the workspace root:

```powershell
& "C:\Users\15728\AppData\Local\Microsoft\WindowsApps\python3.13.exe" tabpfgen\estm_tabpfgen.py --steps 20 --batch-size 32 --folds 3
```

Paper-like setting:

```powershell
& "C:\Users\15728\AppData\Local\Microsoft\WindowsApps\python3.13.exe" tabpfgen\estm_tabpfgen.py --threshold 1.5 --steps 100 --batch-size 64 --context-limit 2000 --folds 3
```

Default weight path:

`C:\Users\15728\.cache\huggingface\hub\models--Prior-Labs--tabpfn_3_5\snapshots\06bf2ba35c80a92a3b9abb436b99cf49e7a0365e\tabpfn-v3.5-20260909.safetensors`

## Outputs

Under `results/tabpfgen`:

- `comparison.csv`: baseline XGB versus TabPFGencore-augmented XGB
- `oof_predictions.csv`: fold predictions
- `generated_candidates.csv`: generated normalized chemistry candidates and teacher ZT predictions
- `estm_loaded.csv`: loaded ESTM subset
- `summary.json`: target threshold and dataset counts
