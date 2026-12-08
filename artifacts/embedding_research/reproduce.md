# Reproduce on the fixed training panel

Use the pinned model and tokenizer snapshots in the registration, the original CoIR snapshot in the local Hugging Face cache, the project's Windows virtual environment, and the Phase B Docker image with the recorded digest. Three model snapshots came from the existing cache. For E5-small and UniXcoder the experiment downloaded the native weights, config and tokenizer files under `local/<revision>/`. The input receipt lists filenames, hashes and byte counts. Download the individual files from `https://huggingface.co/<model>/resolve/<revision>/<file>`. Keep all raw data, weights and matrices outside Git. Use an empty output area for a fresh collection. Saved ranks support offline paired rescoring.

```powershell
$py = '.venv/Scripts/python.exe'
$dir = 'artifacts/embedding_research'
& $py -B "$dir/integrity.py" > "$dir/before.json"
& $py -B "$dir/inputs.py"
foreach ($model in 'e5','small','bge','mini','unix') {
    & $py -B "$dir/benchmark.py" $model A
    if ($LASTEXITCODE -ne 0) { throw "Development run failed for $model" }
}
& $py -B "$dir/compare.py" A
$winner = (Get-Content -Raw "$dir/selection.json" | ConvertFrom-Json).finalist
foreach ($model in 'e5',$winner) {
    & $py -B "$dir/benchmark.py" $model B
    if ($LASTEXITCODE -ne 0) { throw "Confirmation run failed for $model" }
}
& $py -B "$dir/compare.py" B
& $py -B "$dir/verify_finalist.py"
& $py -B "$dir/integrity.py" > "$dir/after.json"
& $py -B -m unittest discover -s tests -v
git diff --check
```

Complete rankings through 200 and the relevant document's full rank are in each encoder/half JSON. Search includes the matrix-vector product and deterministic sort. The matrix is already normalized. Timing columns in summaries follow encode, search, combined order. Rate confidence intervals are in percentage points. Rank histogram bins are 1, 2–10, 11–50, 51–100, 101–200 and 201–8,765. New FP32 matrices are raw per-document indexes, separate from the production deduplicating NPZ cache. The Windows embedding and Linux verification measurements give a composed end-to-end estimate. Docker startup and transfer, disk I/O and application queueing are outside that estimate.
