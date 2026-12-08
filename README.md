# Human vs. AI: Scalable Synthetic Text Detection

MIS 548 Final Project | University of Arizona

**Authors:** Sean Barton and Annie Scarangella

This project compares traditional machine learning and fine-tuned transformer classifiers for distinguishing human-written answers from ChatGPT-generated answers. It also explores linguistic differences, probability calibration and ensemble learning.

- [Live Streamlit demo](https://mis548project.streamlit.app/)
- [Application source code](https://github.com/seanbartonaz/human-ai-text-detector)
- [Fine-tuned models on Hugging Face](https://huggingface.co/seanbarton3/human-ai-detector-models)

## Repository notebooks

| Notebook | Description |
|---|---|
| [TFIDF_Baseline_models.ipynb](TFIDF_Baseline_models.ipynb) | Trains and evaluates TF-IDF Logistic Regression and Linear SVM; calibrates scores and exports metrics and confusion matrices. |
| [Train_DistilBERT_RoBERTa.ipynb](Train_DistilBERT_RoBERTa.ipynb) | Prepares HC3, defines the shared training pipeline, fine-tunes DistilBERT and RoBERTa, and exports checkpoints. |
| [Train_DeBERTa.ipynb](Train_DeBERTa.ipynb) | Continues the shared training workflow for DeBERTa and exports its checkpoint. Requires setup and training functions from the preceding notebook. |
| [Visuals_and_ensemble.ipynb](Visuals_and_ensemble.ipynb) | Loads trained models, calibrates probabilities, optimizes ensemble weights, evaluates test performance, and creates word and phrase visualizations. |

## Dataset and methodology

The project uses the [Human ChatGPT Comparison Corpus (HC3)](https://huggingface.co/datasets/Hello-SimpleAI/HC3). After cleaning, the dataset contains 77,587 answers across 22,215 questions. Labels are 0 (human) and 1 (AI). Duplicate and conflicting answers are removed, and questions are grouped so answers to the same question do not cross partitions.

| Partition | Human | AI | Total |
|---|---:|---:|---:|
| Training | 41,867 | 20,105 | 61,972 |
| Validation / selection | 2,629 | 1,274 | 3,903 |
| Calibration | 2,638 | 1,255 | 3,893 |
| Test | 5,313 | 2,506 | 7,819 |

The question-level split is approximately 80/5/5/10. TF-IDF uses up to 10,000 unigram and bigram features with English stop-word removal. Transformers use their own pretrained tokenizers, a 256-token limit, dynamic padding, weighted cross-entropy, AdamW and validation-F1 early stopping.

## Test results

Reported notebook results at a 0.50 classification threshold. Precision, recall and F1 refer to the AI class.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 94.50% | 91.69% | 91.10% | 91.39% |
| TF-IDF + Linear SVM | 95.18% | 92.06% | 92.98% | 92.52% |
| DistilBERT | 99.72% | 99.36% | 99.76% | 99.56% |
| RoBERTa | 99.80% | 99.44% | 99.92% | 99.68% |
| DeBERTa | 99.85% | 99.56% | 99.96% | 99.76% |
| Equal-weight ensemble | 99.87% | 99.68% | 99.92% | 99.80% |
| Weighted ensemble | **99.88%** | 99.68% | **99.96%** | **99.82%** |

The weighted ensemble improves F1 by 7.30 percentage points over Linear SVM. The equal-weight ensemble has lower test log loss (0.0053 vs. 0.0061) and Brier score (0.0010 vs. 0.0011). Lower values indicate better probability predictions.

### Ensemble weights

Sigmoid calibration is fitted on the calibration partition. Weighted soft voting minimizes validation log loss subject to nonnegative weights summing to one.

| Model | Equal weight | Optimized weight |
|---|---:|---:|
| DistilBERT | 33.33% | 0.00% |
| RoBERTa | 33.33% | 45.08% |
| DeBERTa | 33.33% | 54.92% |

### Linguistic analysis

The ensemble notebook generates frequency charts, heatmaps, distinctive-term comparisons and word clouds using training data only. It compares words, content words, bigrams and trigrams, normalized per 10,000 occurrences of the corresponding n-gram size. Custom tokenization preserves contractions and possessives where possible. These visualizations describe corpus associations, not transformer attention or proof of authorship.

## Getting started

1. Clone this repository or open the notebooks in [Google Colab](https://colab.research.google.com/).
2. Run the installation and setup cells and mount Google Drive when prompted. The notebooks download HC3 as needed.
3. Run `TFIDF_Baseline_models.ipynb` on CPU to reproduce the baseline results.
4. To train from scratch, use a GPU runtime and execute `Train_DistilBERT_RoBERTa.ipynb`. Continue with the DeBERTa notebook using the same initialized runtime or recreate the shared setup, data splits and training functions first. The DeBERTa notebook is not standalone.
5. Alternatively, use the published fine-tuned checkpoints and run `Visuals_and_ensemble.ipynb` on a GPU. Configure the Colab secret `HF_TOKEN` for its Hugging Face login cell. Do not commit credentials.
6. Run the calibration, ensemble evaluation and visualization cells. The notebook exports ensemble configuration and calibrators to Google Drive.

Training notebooks pin Transformers 4.48.3 and Accelerate 1.3.0. Other tools include Python, PyTorch, scikit-learn, NumPy, pandas, SciPy, Matplotlib, Seaborn, WordCloud, Joblib and Hugging Face Hub. The separate application uses Streamlit.

## Limitations and responsible use

- Results are reported on the reconstructed HC3 test partition; the downloaded model archives alone do not independently establish training-set provenance.
- HC3 primarily evaluates human versus ChatGPT answers. Generalization to Claude, Gemini, newer models, other domains and paraphrased text is not established by these metrics.
- The optional independent evaluation requires a labeled external CSV and was not run in the recorded ensemble notebook.
- Inputs longer than 256 transformer tokens are truncated. Dataset formatting artifacts may influence predictions.
- AI authorship detection is not factual verification or disinformation detection by itself. Predictions should not be used as definitive evidence of authorship or misconduct.

## Acknowledgments

HC3 dataset authors, Hugging Face, and the developers of DistilBERT, RoBERTa and DeBERTa.
