# DOCWISE AI v3 — Model card

## Real-data model (SROIE hashed BIO NER)

- **Architecture:** four independent three-class BIO heads, 256 shared feature-hash buckets per head/class, online multinomial SGD, int8 quantized coefficients (3,072 bytes) with global scale. Token text, shape, prefix/suffix, row and relative position, local context. No LLM or pretrained encoder. Checkpoint validation includes length, shape and checksum; no executable pickle.
- **Training:** pinned public SROIE annotation metadata, 477 official training receipts, 149 vendor-group validation, 361 official test. Eight epochs, validation selects epoch 4 and threshold 0.50. Unresolved labels masked field-wise. Positive aligned training documents: 454 merchant, 42 address, 374 date, 150 total. Weak supervision is obtained from exact canonical text spans, not original BIO annotations.
- **Evaluation:** JS reference implementation executed on all official test annotations through GitHub connector. 60.46% field micro F1 vs 59.52% rules. Company 81.33%, address 1.03%, date 88.99%, total 63.03%; all fields exact on 2/361. Unseen-fit-vendor subset (165): 53.16% vs rules 58.44%. Python inference parity verified on fixed probe; full Python reproduction pending. No real OCR benchmark yet. Source and blob hashes, counts and history: `reports/sroie-hashed-evaluation.json`.
- **Limitations:** severe incomplete address alignment, ambiguous repeated totals, receipt transcript vs OCR layout distribution shift, merchant leakage across official split by design, hash collisions, weak labels, uncalibrated model scores, date/amount format constraints. Does not support general invoices, line items, handwriting, multilingual text, currency semantics, tables or payment decisions. Very low all-field exact match, no automatic deployment. A highlighted span is not proof of semantic correctness. Default engine remains rules.
- **Privacy:** only aggregate real-data reports and quantized hashed weights included; no raw real receipts, vendor lists or per-document predictions. Review upstream dataset license and privacy implications before redistribution or further training.

## Synthetic models

Linear BIO model: contextual multinomial logistic regression, JSON coefficients, synthetic 360/90/120 split, 9,141 training tokens, no cross-split merchant groups. Field micro F1 66.4% vs rules 75.6%; hybrid 91.2% on previously inspected test, exploratory. Tiny Transformer: 143,052 parameters, 2 encoder layers, four independent heads, random initialization, same synthetic training and validation. Field micro F1 36.8% on previously inspected test. Learned model has weak layout generalization; neither result demonstrates real receipt accuracy. A separate 24-image synthetic OCR diagnostic had no normalized character errors; hybrid 87.5% F1 and neural 42.2%. Small and clean; not real-world OCR validation. See frozen JSON reports for per-field metrics and predictions on fictional data.

## Fine-tuned DistilBERT (owner-executed experiment)

- Base: `distilbert/distilbert-base-uncased`, revision `12040accade4e8a0f71eabdb258fecc2e7e948be`. Independent field BIO heads, masked unresolved labels, first-subword targets and overlapping windows. Safetensors local inference; model checkpoint is retained by the owner, not bundled.
- Same official SROIE transcript test (361 receipts), 477 train and 149 vendor-group validation. Three epochs, best validation epoch 2 (59.59% F1), threshold 0.80. Owner's aggregate report: `reports/distilbert-evaluation.json`.
- Test field micro F1 64.88% vs 59.52% rules; precision 78.68%, recall 55.19%. Company 84.41%, address 3.12%, date 89.50%, total 68.03%. Only 5/361 all fields exact. 70 merchant groups overlap across source splits. Address supervision available in just 42 training receipts. No independent unseen-vendor or real-image OCR result for this checkpoint.
- Owner verified browser inference: sample extracted date and total, left merchant and address blank. In v3 the optional fusion uses supported values from either engine when the other abstains, exposes source evidence and abstains on conflicting or ambiguous values. Fusion tests use a controlled model substitute; its real-data performance remains unmeasured. Do not claim production-grade extraction or calibrated confidence.
- Reproduce with `bash Research.command`; run saved weights using `bash Start.command models/YOUR_CHECKPOINT`. The packaging environment did not rerun pretrained training or actual checkpoint inference.

## Intended use

Educational NLP / document processing portfolio and human-reviewed local demo. Not for unattended accounting, compliance, tax, payments or sensitive production systems. Mandatory review and explicit model selection preserve visibility into failures, not a guarantee of accuracy or security.
