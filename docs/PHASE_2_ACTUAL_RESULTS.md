# Phase 2 completed experiment — user-reported results

Reported by the user from their completed Colab run and Windows inference. The actual private checkpoint and report files have not been transferred into this development workspace.

- Dataset: BreaKHis v1 fixed splits (5,107 train, 1,542 validation, 1,135 test).
- Training: CUDA, torch 2.14.1+cu130, torchvision 0.29.1+cu130; 8 epochs completed, best checkpoint epoch 3, validation Macro F1 0.7260434938. Early stopping after five epochs without improvement.
- Test image accuracy 0.8766519824; balanced accuracy 0.8731136158; malignant precision 0.8723076923; recall 0.9086538462; specificity 0.8375733855; malignant F1 0.8901098901; Macro F1 0.8747738206; ROC-AUC 0.9459048372.
- Confusion matrix (rows actual benign/malignant; columns predicted benign/malignant): [[428,83],[57,567]]. Majority-class baseline accuracy 0.5497797357.
- Held-out group level: 11 conservative specimen groups (3 benign and 8 malignant), all correctly classified. Not a claim of clinical accuracy.
- Train/validation accuracy at best epoch: 97.20% / 72.96%; epoch 8: 99.31% / 70.88%. Overfitting is evident; keep validation-selected checkpoint, do not tune against the held-out set.
- User confirmed Windows CPU standalone inference: benign score 0.9149651527, malignant score 0.0850349218, class benign, Epoch 3. Scores are not calibrated diagnostic probabilities.
- Data leakage checks use inferred groups and exact hashes; no near-duplicate or external dataset validation.
