import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve

all_scores = []
all_labels = []

result_file = "./output"
for file in os.listdir(result_file):
    if file.endswith(".json"):
        with open(f"{result_file}/{file}", "r") as f:
            data = json.load(f)
        for item in data:
            sum = 0.0
            n = len(item["sscd_list"])
            for i in range(n):
                sum = item["sscd_list"][i] + sum
            if item["is_training"]:
                all_labels.append(1)
                all_scores.append(sum / n)
            else:
                all_labels.append(0)
                all_scores.append(sum / n)

all_scores = np.array(all_scores)
all_labels = np.array(all_labels)
print(all_scores.shape)

auc = roc_auc_score(all_labels, all_scores)

thresholds = np.linspace(all_scores.min(), all_scores.max(), 1000)
best_acc = 0
best_thr = 0
for t in thresholds:
    preds = (all_scores >= t).astype(int)
    acc = accuracy_score(all_labels, preds)
    if acc > best_acc:
        best_acc = acc
        best_thr = t

print(f"ACC: {best_acc:.4f}")
print(f"AUC: {auc:.4f}")

