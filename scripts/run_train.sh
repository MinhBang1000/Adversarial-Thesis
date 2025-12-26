#!/usr/bin/env bash
set -e

# Always use the Python from the currently activated venv
PYTHON="$(which python)"

echo "Using Python interpreter: $PYTHON"
$PYTHON --version

# 1) Train n-gram / Random Forest baseline
# $PYTHON main_n_gram_classifier_train.py

# 2) Train BERT classifier
$PYTHON main_classification_fine_tuning.py \
  --model_name bert \
  --model_name_or_path bert-base-cased

# 3) Train DeBERTa classifier
$PYTHON main_classification_fine_tuning.py \
  --model_name deberta \
  --model_name_or_path microsoft/deberta-v3-base

# 4) Train GPT-2 classifier
$PYTHON main_classification_fine_tuning.py \
  --model_name gpt2 \
  --model_name_or_path gpt2
