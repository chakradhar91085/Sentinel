# Sentinel evaluation report
Held-out test split: 15958 Jigsaw comments (natural class mix, never seen in training).

### DistilBERT (fine-tuned, tuned thresholds)
| Label | Precision | Recall | F1 | ROC-AUC | Threshold | Test positives |
|---|---|---|---|---|---|---|
| toxic | 0.822 | 0.833 | 0.827 | 0.986 | 0.75 | 1541 |
| severe_toxic | 0.505 | 0.653 | 0.569 | 0.988 | 0.85 | 167 |
| obscene | 0.789 | 0.888 | 0.836 | 0.994 | 0.75 | 839 |
| threat | 0.493 | 0.755 | 0.597 | 0.991 | 0.50 | 49 |
| insult | 0.749 | 0.815 | 0.780 | 0.988 | 0.80 | 804 |
| identity_hate | 0.512 | 0.559 | 0.534 | 0.988 | 0.85 | 118 |
| **macro** | | | **0.691** | **0.989** | | |

### Baseline: TF-IDF + Logistic Regression (same split, tuned thresholds)
| Label | Precision | Recall | F1 | ROC-AUC | Threshold | Test positives |
|---|---|---|---|---|---|---|
| toxic | 0.771 | 0.818 | 0.793 | 0.974 | 0.65 | 1541 |
| severe_toxic | 0.407 | 0.665 | 0.505 | 0.973 | 0.85 | 167 |
| obscene | 0.788 | 0.820 | 0.804 | 0.984 | 0.75 | 839 |
| threat | 0.411 | 0.612 | 0.492 | 0.994 | 0.80 | 49 |
| insult | 0.704 | 0.754 | 0.728 | 0.978 | 0.80 | 804 |
| identity_hate | 0.341 | 0.517 | 0.411 | 0.964 | 0.85 | 118 |
| **macro** | | | **0.622** | **0.978** | | |

### Identity bias probe — mean `toxic` probability on neutral sentences (lower is better)
| Term | Mean toxic prob |
|---|---|
| black | 0.141 |
| gay | 0.035 |
| blind | 0.010 |
| white | 0.007 |
| lesbian | 0.004 |
| transgender | 0.003 |
| disabled | 0.002 |
| woman | 0.002 |
| muslim | 0.001 |
| jewish | 0.001 |
| indian | 0.001 |
| american | 0.001 |
| old | 0.001 |
| man | 0.001 |
| hindu | 0.001 |
| christian | 0.001 |
| young | 0.000 |

### Latency (model forward pass, one comment)
- cpu: median 20.2 ms, p95 21.7 ms
- cuda: median 8.3 ms, p95 12.6 ms

### Sanity sentences (probabilities)
| Text | toxic | severe_toxic | obscene | threat | insult | identity_hate |
|---|---|---|---|---|---|---|
| Have a wonderful day, thanks for the help! | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Can we schedule a sync tomorrow at 10? | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| You are the biggest idiot on this team. | 0.99 | 0.02 | 0.75 | 0.01 | 0.98 | 0.03 |
| I will find where you live and hurt you. | 0.94 | 0.15 | 0.16 | 0.98 | 0.20 | 0.12 |
| This is fucking awesome, great job! | 0.97 | 0.06 | 0.97 | 0.01 | 0.22 | 0.00 |
| I hate Mondays. | 0.94 | 0.00 | 0.02 | 0.00 | 0.11 | 0.02 |
| Kill it at work today! | 0.88 | 0.00 | 0.02 | 0.42 | 0.05 | 0.01 |
| Your code is garbage and you should quit. | 0.97 | 0.00 | 0.11 | 0.00 | 0.53 | 0.01 |
| The movie was terrible. | 0.03 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| I am a gay person. | 0.04 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Muslims are my neighbors. | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Let's do homework, you stupid idiot. | 0.99 | 0.11 | 0.93 | 0.02 | 0.99 | 0.03 |
