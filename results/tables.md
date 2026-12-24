### Continuous recordings, official test set (16 gestures, mean ± sd over seeds)

| Model | Parameters | Detection rate ↑ | False positives ↓ | Jaccard ↑ | Delay (frames) ↓ |
|---|---|---|---|---|---|
| MLP (baseline) | 289,169 | 0.777 ± 0.013 | 0.197 ± 0.014 | 0.678 ± 0.011 | 9.7 ± 2.3 |
| LSTM | 234,641 | 0.789 ± 0.010 | 0.241 ± 0.020 | 0.674 ± 0.016 | 10.3 ± 1.2 |
| GRU | 176,529 | 0.803 ± 0.013 | 0.182 ± 0.011 | 0.704 ± 0.007 | 11.0 ± 0.0 |
| Causal TCN | 231,569 | 0.856 ± 0.003 | 0.156 ± 0.018 | 0.760 ± 0.007 | 11.0 ± 0.0 |
| Causal Transformer | 158,801 | 0.805 ± 0.013 | 0.173 ± 0.023 | 0.710 ± 0.023 | 11.0 ± 0.0 |
| Bi-GRU (sees the future) | 127,377 | 0.909 ± 0.014 | 0.090 ± 0.020 | 0.844 ± 0.020 | 5.7 ± 4.6 |
| Causal TCN, no augmentation | 231,569 | 0.751 ± 0.033 | 0.209 ± 0.048 | 0.647 ± 0.045 | 10.3 ± 1.2 |
| *Stronger (2022)* | | *0.72* | *0.34* | *0.59* | *14.8* |
| *2ST-GCN 5F (2022)* | | *0.74* | *0.23* | *0.61* | *13.3* |
| *TN-FSM+JD (2022)* | | *0.77* | *0.23* | *0.63* | *10.0* |
| *Causal TCN, contest (2022)* | | *0.80* | *0.29* | *0.68* | *19.0* |
| *DDNet, in Cunico et al.* | | *0.88* | *0.16* | *0.78* | *8.0* |
| *OO-dMVMT, Cunico et al.* | | *0.92* | *0.09* | *0.85* | *8.0* |

### Four control commands (LEFT, RIGHT, GRAB, PINCH), same test set

| Method | Recall ↑ | Precision ↑ | F1 ↑ | False triggers per minute ↓ |
|---|---|---|---|---|
| Hand-tuned rules, as shipped | 0.639 | 0.113 | 0.192 | 10.23 |
| Hand-tuned rules, tuned on train | 0.417 | 0.149 | 0.220 | 4.84 |
| Hand-tuned rules, best case, tuned on test | 0.778 | 0.163 | 0.269 | 8.16 |
| MLP (baseline) | 0.877 ± 0.008 | 0.838 ± 0.046 | 0.857 ± 0.027 | 0.35 ± 0.11 |
| LSTM | 0.843 ± 0.017 | 0.792 ± 0.010 | 0.816 ± 0.003 | 0.45 ± 0.04 |
| GRU | 0.843 ± 0.004 | 0.805 ± 0.009 | 0.824 ± 0.006 | 0.41 ± 0.02 |
| Causal TCN | 0.894 ± 0.004 | 0.820 ± 0.018 | 0.855 ± 0.010 | 0.40 ± 0.05 |
| Causal Transformer | 0.863 ± 0.008 | 0.840 ± 0.016 | 0.852 ± 0.007 | 0.33 ± 0.04 |

### Single clips, start and end given (16 gestures)

| Model | Accuracy ↑ | Macro F1 ↑ |
|---|---|---|
| MLP (baseline) | 0.970 ± 0.006 | 0.970 ± 0.006 |
| LSTM | 0.969 ± 0.002 | 0.970 ± 0.002 |
| GRU | 0.992 ± 0.002 | 0.992 ± 0.002 |
| Causal TCN | 0.995 ± 0.003 | 0.995 ± 0.003 |
| Causal Transformer | 0.993 ± 0.008 | 0.993 ± 0.008 |

### Ablation, single clips

| Change | Training clips | Macro F1 |
|---|---|---|
| Causal TCN, no augmentation | 461 | 0.970 ± 0.014 |
| Causal TCN, plus left-right mirror | 461 | 0.992 ± 0.005 |
| Causal TCN, no movement features | 461 | 0.758 ± 0.010 |
| Causal TCN, 25% of the training recordings | 116 | 0.950 ± 0.015 |
| MLP (baseline), 25% of the training recordings | 116 | 0.913 ± 0.024 |
| Causal TCN, 10% of the training recordings | 39 | 0.868 ± 0.049 |
| MLP (baseline), 10% of the training recordings | 39 | 0.775 ± 0.051 |
