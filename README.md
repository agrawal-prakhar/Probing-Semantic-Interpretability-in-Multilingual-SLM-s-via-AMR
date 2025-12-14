# Probing Semantic Interpretability in Multilingual LLMs via AMR

This project investigates how semantic information is encoded across different layers in multilingual language models using Abstract Meaning Representation (AMR) features. We probe three transformer models—BERT (English-only), mBERT (multilingual), and XLM-RoBERTa—to understand where and how semantic roles are represented in their internal representations.

## Overview

The project uses **probing** (supervised classification) to determine which layers of pre-trained language models best encode semantic features. We extract semantic role information from AMR graphs and train linear probes to predict these features from model embeddings at each layer.

### Research Question

**Do non-English languages encode semantic information in different layers compared to English?**

This hypothesis is tested by comparing probe performance across languages and model layers.

## Methodology

### 1. Data Processing
- Processes AMR data from the MASSIVE dataset
- Extracts semantic features: ARG0 (agent), ARG1 (patient), ARG2 (beneficiary), negation, and temporal markers
- Organizes data by language for cross-lingual analysis

### 2. Model Embedding Extraction
- Extracts CLS token embeddings from all layers of three models:
  - **BERT-base** (English-only)
  - **mBERT** (multilingual BERT)
  - **XLM-RoBERTa** (multilingual)
- Captures representations from the embedding layer through all transformer layers

### 3. Probe Training
- Trains linear probes (Logistic Regression) for each (layer, feature, language) combination
- Evaluates probe accuracy and F1 scores to identify which layers best encode each semantic feature
- Performs language-specific analysis to compare encoding patterns across languages

### 4. Analysis & Visualization
- Identifies the best-performing layer for each semantic feature per language
- Compares English vs. non-English languages to test the hypothesis
- Generates visualizations showing:
  - Accuracy and F1 scores by layer for each feature
  - Best layer heatmaps across languages
  - English vs. non-English comparisons

## Project Structure

The codebase is organized into three main model directories:
- **BERT**: English-only BERT analysis (Baseline)
- **mBERT**: Multilingual BERT analysis
- **XLM-R**: XLM-RoBERTa analysis

Each directory contains preprocessing, probe training, and language-specific analysis pipelines. Results and visualizations are organized in corresponding data subdirectories.

## Key Findings

The analysis reveals:
- Which layers encode semantic information most effectively
- Differences in encoding patterns between English and non-English languages
- Model-specific variations in semantic representation across layers

## Requirements

See `requirements.txt` for dependencies. Main libraries include:
- PyTorch and Transformers (for model loading)
- scikit-learn (for probe training)
- pandas and numpy (for data processing)
- matplotlib and seaborn (for visualization)
