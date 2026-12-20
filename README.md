# DOCWISE AI

[**Try the receipt demo**](https://docwise-ai.onrender.com) · [Model evaluation](reports/distilbert-evaluation.json) · [API benchmarks](reports/api-benchmark.json) · [CI runs](https://github.com/dbee-git/DOCWISE-AI/actions)

Extract merchant, address, date and total from a receipt. Click a field to inspect its source, correct the result and export reviewed JSON or CSV.

**Try it in a minute.** Open the demo, select **Hybrid**, then choose **Try a sample receipt**. Inspect the evidence and approve all four fields to enable export. The hosted demo uses a bundled sample. Run locally for your own PDFs, images, pasted text and optional DistilBERT inference.

![DOCWISE review workspace](reports/workspace.png)

## Run locally with Docker

```bash
git clone https://github.com/dbee-git/DOCWISE-AI.git
cd DOCWISE-AI
docker compose up --build -d --wait
curl -fsS http://localhost:8767/api/status
```

Open [the local workspace](http://localhost:8767). Stop it with `docker compose down`. For the optional CPU transformer, set `DOCWISE_MODEL_PATH` to the absolute path of your local checkpoint directory and run `docker compose -f compose.yaml -f compose.transformer.yaml up --build -d --wait`. The weights stay outside Git.

## What the experiments show

Fine-tuned DistilBERT achieved **64.88% overall field F1** against **59.52% for rules** on 361 SROIE receipt transcripts. The gain of 5.36 percentage points hides a weakness. DistilBERT scored only **3.12% F1 on complete addresses**. These experiments use annotated transcripts and do not measure OCR quality.

### Can a reviewer recover missing address lines?

In 337 of 361 test receipts, the full transcript lacked at least one reference address token or one required repetition after case folding and splitting on punctuation. This diagnostic includes formatting differences. It helps explain why copying text can miss parts of the reference.

A logistic classifier scores the first 16 lines using position, street and postal patterns, and neighboring lines. Substring matching supplied weak positive labels on 475 of 477 training receipts. We selected the threshold by token F1 on 149 validation receipts grouped by vendor.

| Evaluation set | Candidates | Exact addresses | Field F1 | Token precision | Token F1 |
|---|---:|---:|---:|---:|---:|
| All test receipts | 317/361 | 6 | 1.77% | 91.85% | 63.70% |
| Vendor absent from training and validation | 83/98 | 0 | 0.00% | 93.82% | 66.09% |

Token scores count overlapping alphanumeric tokens with repetitions across receipts, ignoring order within each receipt. Vendor groups use normalized company names. The unseen subset is part of the existing test set. These results measure the candidate generator alone.

The classifier scored below DistilBERT on complete addresses. The local app offers **Review partial address** only when the original address is missing and there are no alternatives. The reviewer can inspect the source, edit the suggestion or leave the field blank. The suggestion never replaces a prediction automatically.

[Study results](reports/address.json) · [Training and evaluation](scripts/address_study.py) · [Inference](docwise/address.py)

To reproduce in a development environment with the project dependencies installed, run the following from the repository root. Training rewrites the classifier and study report.

```bash
python -m pip install scikit-learn
python -m scripts.fetch_metadata
python -m scripts.prepare_sroie --metadata-dir data/sroie-metadata --revision 77c4c11490e3c4179ee22f86611569c71c04b5f9
OPENBLAS_NUM_THREADS=1 python -m scripts.address_study
```

### Local API latency

| Engine | Median | p95 |
|---|---:|---:|
| Rules | 15.46 ms | 16.96 ms |
| Linear | 16.24 ms | 18.02 ms |
| Hybrid | 16.55 ms | 18.60 ms |
| Real hashed | 20.84 ms | 23.65 ms |
| DistilBERT | 55.13 ms | 62.75 ms |
| DistilBERT + rules | 54.81 ms | 72.66 ms |

All 300 measured requests completed in the original local benchmark. Each engine received three warmups and 50 sequential requests using the same PDF, including curl startup. These timings predate address suggestions. They measure neither extraction accuracy nor concurrent load.

## Quick start (macOS)

Use Python 3.11 or 3.12. Install Tesseract if you want image or scan OCR.

```bash
brew install tesseract
bash Start.command
```

Open **http://127.0.0.1:8765**. Choose **Try a sample receipt**, locate the evidence, review all four fields, and export. Change a value to see approval reset. `samples/` contains fictional PDF, PNG, scanned PDF and text examples. The sample respects the selected engine. Open **Or paste receipt text** for direct text extraction. The result header displays the actual engine. The default rules engine is deliberately conservative. Select **SROIE NER · real transcript research** to try the real-data model; it is not reliable enough for automatic extraction. Review every result. Do not expose the development server to the internet.

Manual setup (Linux/macOS):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn docwise.api:app --host 127.0.0.1 --port 8765 --no-access-log
```

## Architecture

```mermaid
flowchart LR
    D[PDF / image / text] --> I[Bounded ingestion]
    I --> O[PyMuPDF text or Tesseract OCR]
    O --> W[Words + pages + normalized boxes]
    W --> R[Conservative rules]
    W --> N[Real SROIE masked field BIO NER]
    W --> S[Synthetic linear / tiny Transformer research]
    W -.-> T[Optional DistilBERT checkpoint]
    R --> V[Typed validation and ambiguity]
    N --> V
    S --> V
    T -.-> V
    V --> H[Evidence + mandatory review]
    H --> X[JSON / CSV]
```

- **Ingestion:** bounded file size, pages, pixels, tokens; PDF text extraction with OCR fallback; optional force OCR for mixed PDFs; invalid/encrypted input rejected. English OCR only.
- **NLP:** BIO word labelling. Independent three-class heads for four fields mask unresolved labels rather than falsely labelling missing annotations as negatives. The real-data classifier uses contextual hashed lexical/shape/position features, online multinomial SGD, int8 coefficient storage and explicit source spans. The tiny Transformer is a separate 143,052-parameter PyTorch encoder trained from random initialization on synthetic text. The optional DistilBERT path shares the field-mask approach and performs whole-word subword alignment with overlapping windows.
- **Review:** source evidence, alternatives and typed date/amount checks, manual correction with approval reset, JSON original/reviewed provenance, CSV formula escaping. Model scores are not calibrated correctness probabilities.
- **Safety:** no document database, cloud APIs or telemetry; upload processing per request (framework may spool files); local trusted-host/origin restrictions, file limits, concurrency guard and browser headers. Not malware sandboxing, authentication or guaranteed secure deletion.

## Real-data research — SROIE transcript benchmark

Actual real data training and evaluation executed through the GitHub-connected JavaScript reference runner. Source: [ICDAR2019-SROIE](https://github.com/jsdnrs/ICDAR2019-SROIE), pinned revision `77c4c11490e3c4179ee22f86611569c71c04b5f9`. The extension has **626 training + 361 test receipts**. We reserved 149 official training receipts by deterministic vendor-key groups, fitted on 477 and evaluated the entire official test of 361 after selecting epoch and threshold on validation. Exact cross-split text duplicates: zero in the executed audit. Official train and test do contain overlapping vendor keys; an unseen-fit-vendor subset is reported separately. No raw real receipt text or images are bundled. [Dataset source / terms](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE).

| Official test, annotated transcripts | Rules | Real hashed BIO NER |
|---|---:|---:|
| Field micro precision | 79.7% | 71.0% |
| Field micro recall | 47.5% | 52.6% |
| Field micro F1 | 59.52% | 60.46% |
| Merchant F1 | 59.56% | 81.33% |
| Address F1 | 0.00% | 1.03% |
| Date F1 | 90.99% | 88.99% |
| Total F1 | 60.43% | 63.03% |
| All four fields exact | 0/361 | 2/361 |
| Unseen-fit-vendor subset micro F1 (165 receipts) | 58.44% | 53.16% |

Metric: normalized field exact match. Wrong non-null output counts as a false positive and a false negative if gold exists. Field micro F1 is not whole-document accuracy. Results are on **supplied text annotations, not real OCR images**. A 0.94-percentage-point overall gain and a merchant-specific gain do not establish superiority: the model lost precision, performed worse on unseen merchants and failed most addresses. Rules remain the default. Do not quote the synthetic hybrid score as real accuracy.

### What the source audit uncovered

The v1 all-or-nothing exact alignment rule would have accepted only five official training records, while the public metadata contains 626. In the executed source audit, 579 training addresses lacked an exact contiguous alignment and 448 totals had multiple matching positions. Some labelled address text is not fully present in the supplied transcription. This creates an inherent constraint for extractive models. V2 replaces this flawed filtering with masked independent BIO heads: unresolved fields contribute zero loss rather than incorrect O labels. Real fitted positive supervision: company 454, address 42, date 374, total 150 documents. See `reports/sroie-source-audit.json`, `reports/sroie-hashed-evaluation.json`, and `MODEL_CARD.md`.

The shipped `models/real-hashed/weights.bin` is the actual quantized checkpoint from the real-data experiment, checksum verified. Python inference matches the JavaScript feature/probability/prediction probe. **Full Python real-data reproduction is still pending** because the raw corpus could be read through the GitHub connection but not downloaded to the local Python environment. Node and Python scripts are included for independent reproduction.

```bash
python -m scripts.fetch_metadata
# Node.js 20+; no packages required:
node scripts/train_real.mjs data/sroie-metadata
# independently evaluate the shipped model in Python:
python -m scripts.verify_real
```

`fetch_metadata` verifies the pinned Git blob hashes before saving to ignored `data/`. The reference training script uses the same fixed split, eight SGD epochs, validation checkpoint and confidence selection, and quantized weights. Reports are aggregate-only by default. Do not distribute raw receipts, raw predictions or sensitive model outputs without reviewing upstream license and privacy requirements. Source corpus access and results are separate from production service validation.

## Synthetic experiments (separate, not real-data metrics)

360 train / 90 validation / 120 test invented receipts with disjoint merchant groups; 9,141 training tokens. Initial linear model and follow-up hybrid are retained for comparison. The hybrid and tiny Transformer were evaluated on a previously inspected test set and are **exploratory**, not independent generalization estimates.

| Model | Field micro F1 on original synthetic text test |
|---|---:|
| Rules | 75.6% |
| Linear BIO NER | 66.4% |
| Field-specific hybrid (exploratory) | 91.2% |
| Tiny PyTorch Transformer (exploratory) | 36.8% |

The randomly initialized neural encoder failed to generalize to unseen synthetic layouts. It is not the default, and is **not** fine-tuned BERT. A new 24-image generated OCR diagnostic included clean, slightly rotated, downsampled/blurred and JPEG-compressed variants. Tesseract produced zero character errors after whitespace/case normalization on this relatively easy set; hybrid field F1 was 87.5% and tiny Transformer F1 was 42.2% on the OCR text. These are limited stress checks, not real-world OCR accuracy.

```bash
python -m scripts.synthetic
OPENBLAS_NUM_THREADS=1 python -m scripts.train_linear
python -m scripts.compare_hybrid
pip install -r requirements-neural.txt
OPENBLAS_NUM_THREADS=1 python -m scripts.train_neural
python -m scripts.stress_ocr --n 24
DOCWISE_NEURAL="$PWD/models/synthetic-transformer" python -m uvicorn docwise.api:app --host 127.0.0.1 --port 8765
```

## Completed experiment — pretrained DistilBERT

The owner completed fine-tuning and local browser inference; see `reports/distilbert-evaluation.json`. Model revision `12040accade4e8a0f71eabdb258fecc2e7e948be`; pinned SROIE metadata revision `77c4c11490e3c4179ee22f86611569c71c04b5f9`. The experiment used 477 train, 149 vendor-group validation and 361 official test transcripts. Three epochs, best validation F1 59.59% at epoch 2, threshold 0.80, reported training time 88.69 s. No real-image OCR accuracy claim is made.

| Official test (annotated text) | Rules | DistilBERT |
|---|---:|---:|
| Field micro F1 | 59.52% | 64.88% |
| Precision | 79.67% | 78.68% |
| Recall | 47.51% | 55.19% |
| Company F1 | 59.56% | 84.41% |
| Address F1 | 0.00% | 3.12% |
| Date F1 | 90.99% | 89.50% |
| Total F1 | 60.43% | 68.03% |
| All fields exact | 0/361 | 5/361 |

The model extracted 797 of 1,444 labelled fields correctly (baseline 686). This is a 5.35 percentage-point F1 gain on the official transcript benchmark, not a whole-document accuracy score. 70 merchant groups overlap across source splits; unseen-vendor transformer performance is not established. Only 42 training receipts have aligned address labels. The owner's browser sample produced the date and total correctly, abstaining on the merchant and address (2/4); the baseline extracted 4/4 on that sample. A new fusion engine is therefore available: equal normalized predictions agree, a missing value can use the other engine's evidence, and disagreements or ambiguities abstain until review. Scores from different engines are never compared. **Fusion is not independently benchmarked**; no accuracy uplift is claimed. Rules remain the default. The report is supplied by the owner and has not been rerun in the release packaging environment.

To reproduce fine-tuning on a network-enabled machine (not necessary if you already have a checkpoint):
```bash
bash Research.command
```

Alternatively, after uploading the project to GitHub, use **Actions → Opt-in SROIE transformer research → Run workflow**. This manual workflow uses GitHub-hosted CPU compute; usage limits may apply. It uploads only aggregate results, not weights or source data. It is authored, not run remotely in this release.

To run a saved checkpoint (the launcher selects an appropriate environment and checks dependencies):

```bash
bash Start.command models/sroie-distilbert-YYYYMMDD-HHMMSS
```

Use the actual generated directory. To evaluate real OCR separately, prepare the Hugging Face dataset with `python -m scripts.prepare_sroie --revision main --out data/sroie-with-images --ocr-test` and evaluate the frozen model using `python -m scripts.evaluate_checkpoint --checkpoint models/YOUR_CHECKPOINT --data data/sroie-with-images --out reports/real-ocr.json`. Before comparing, confirm that the dataset manifest uses the same source edition and test IDs. `main` resolves to a model/dataset commit SHA; no automatic model downloads during app serving. `--base-path` permits a trusted cached local base checkpoint. Do not represent real OCR performance, independent fusion accuracy or remote CI as verified until their corresponding experiment has actually run.

## Testing and repository map

```bash
pip install pytest httpx
python -m pytest -q
# Start the server in another terminal; browser network test:
pip install playwright
python -m playwright install chromium
python -m scripts.browser_smoke
```

**49 automated tests passed locally** (including optional PyTorch tests and controlled fusion integration); browser smoke passed through an in-process bridge including selected sample engine, pasted text, evidence and exports. The original owner checkpoint is not included, so the new fusion path has not been run with that actual checkpoint in the packaging environment. CI is configured but not remotely verified. See `reports/test-results.txt`.

| Directory | Contents |
|---|---|
| `docwise/` | ingestion, extraction, partial-label objective, real checkpoint, neural inference, API, metrics |
| `scripts/` | data adapter, training, pinned fetch, real-model reproduction, OCR checks, browser smoke |
| `static/` | local interactive review workspace |
| `models/` | real hashed NER, synthetic linear and tiny Transformer weights |
| `reports/` | actual metrics, source audit, screenshot and test evidence |
| `tests/` | regression checks |
| `.github/workflows/` | core CI and explicit opt-in external training |

## Attribution and contribution

DOCWISE independently implements the document intelligence idea originally discussed using [Kaileshwar16/multi-modal-chatbot](https://github.com/Kaileshwar16/multi-modal-chatbot) as inspiration; no source from that repository is included. Real-data work credits the SROIE challenge authors (Huang et al., ICDAR 2019) and jsdnrs's public extension. Review the upstream dataset notice and license. Implementation was AI-assisted. Reproduce the experiments, inspect failures and document your own modifications before interviews; do not imply personal implementation or pretrained training beyond what you actually performed.

### Evaluate the new fusion policy (optional, no retraining)

On the machine with the prepared data and saved checkpoint:

```bash
source .research-venv/bin/activate
python -m scripts.evaluate_checkpoint --checkpoint models/YOUR_CHECKPOINT --data data/sroie --out reports/fusion-evaluation.json
```

This compares rules, the frozen DistilBERT checkpoint and the v3 fusion policy on the previously used test set. The fusion result is exploratory, not independent validation. No test-set tuning or raw real-receipt predictions are exported.
