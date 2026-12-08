# Hyperparameter Tuning Experiment

**Course:** Artificial Neural Network Practical Assignments
**Roll No.:** 8048
**Assignment:** Hyperparameter Tuning Experiment

## Aim
Select one neural-network task and tune at least three hyperparameters: learning rate, batch size and number of hidden neurons. Present the results in a table, identify the best configuration and explain the trade-off between accuracy and training time.

## Task and data
- **Task:** binary classification of the "two moons" dataset.
- **Data:** 6000 points generated with NumPy (noise = 0.25, fixed seed 8048). Split 60% train / 20% validation / 20% test. Features are standardised with the training-set mean and standard deviation.
- **Libraries:** Python, NumPy and Matplotlib only. No scikit-learn.

## Model
A neural network written from scratch in NumPy: 2 inputs, one hidden layer with tanh, one sigmoid output, binary cross-entropy loss, trained with mini-batch gradient descent and back-propagation. Every run uses 60 epochs.

## What was tuned (3 x 3 x 3 = 27 configurations)
| Hyperparameter | Values |
|---|---|
| Learning rate | 0.01, 0.1, 0.5 |
| Batch size | 16, 64, 256 |
| Hidden neurons | 4, 16, 64 |

Each configuration is trained 3 times (seeds 0, 1, 2) and the results are averaged. Training time covers only the weight-update loop. The best configuration is chosen by **validation accuracy**; test accuracy is reported only to check the choice.

## How to run
```
pip install numpy matplotlib
python hyperparameter_tuning.py
```
The table and figures are saved in the `outputs/` folder (about 20 seconds on a normal laptop).

## Results (top 10 of 27, ranked by validation accuracy)
| Rank | Learning rate | Batch size | Hidden neurons | Train acc (%) | Val acc (%) | Val std (%) | Test acc (%) | Time (s) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.5 | 64 | 4 | 94.3 | 94.1 | 0.1 | 93.7 | 0.07 |
| 2 | 0.5 | 16 | 16 | 94.4 | 94.0 | 0.4 | 94.0 | 0.26 |
| 3 | 0.1 | 16 | 64 | 94.4 | 94.0 | 0.1 | 93.9 | 0.32 |
| 4 | 0.5 | 64 | 16 | 94.3 | 93.9 | 0.1 | 94.1 | 0.08 |
| 5 | 0.1 | 16 | 16 | 94.3 | 93.8 | 0.2 | 94.1 | 0.27 |
| 6 | 0.1 | 64 | 64 | 94.4 | 93.8 | 0.1 | 94.0 | 0.15 |
| 7 | 0.5 | 256 | 64 | 94.2 | 93.8 | 0.2 | 93.8 | 0.10 |
| 8 | 0.5 | 64 | 64 | 94.2 | 93.8 | 0.1 | 93.6 | 0.15 |
| 9 | 0.1 | 16 | 4 | 94.3 | 93.8 | 0.3 | 93.9 | 0.24 |
| 10 | 0.5 | 16 | 4 | 93.7 | 93.7 | 0.4 | 93.4 | 0.26 |

The full table is in `outputs/results_table.csv` and `outputs/results_table.md`.

**Best configuration:** learning rate 0.5, batch size 64, 4 hidden neurons. Validation accuracy 94.1%, test accuracy 93.7%, training time about 0.07 s.

**Best trade-off** (fastest configuration within 1 point of the best validation accuracy): learning rate 0.5, batch size 256, 16 hidden neurons. Validation accuracy 93.5%, test accuracy 93.9%, training time about 0.05 s.

## Figures
| File | What it shows |
|---|---|
| `outputs/fig0_dataset.png` | the training data |
| `outputs/fig1_loss_curves_learning_rate.png` | training loss for the three learning rates |
| `outputs/fig2_accuracy_heatmaps.png` | validation accuracy for all 27 configurations |
| `outputs/fig3_accuracy_vs_time.png` | accuracy against training time, best and trade-off marked |
| `outputs/fig4_decision_boundary_best.png` | decision boundary of the best configuration on the test set |
| `outputs/fig5_main_effects.png` | average effect of each hyperparameter on accuracy and time |

## Observations
1. **Learning rate has the biggest effect on accuracy and almost none on time.** Mean validation accuracy rose from 87.2% (0.01) to 91.6% (0.1) to 93.4% (0.5), while mean training time stayed at about 0.15 s. With 0.01 the loss is still falling slowly after 60 epochs (Figure 1), so the model has not finished learning. The curve for 0.5 is noisy, which suggests it is close to the largest rate that still trains steadily.
2. **Batch size controls training time.** A smaller batch means more weight updates per epoch. Mean time was 0.28 s for batch 16, 0.10 s for batch 64 and 0.06 s for batch 256. Small batches also gave higher accuracy in 60 epochs (92.5%, 91.0%, 88.7%), because they make more updates.
3. **More hidden neurons help a little and cost a little time.** Mean accuracy went 89.1%, 91.2%, 91.9% for 4, 16 and 64 neurons, and mean time went 0.12 s, 0.13 s, 0.19 s. The moons problem is simple, so 4 neurons are enough when the learning rate and batch size are good. The best configuration uses only 4.
4. **The trade-off between accuracy and time.** The most accurate group of configurations (about 93.5% to 94.1%) contains runs that differ a lot in time. For example, learning rate 0.1 with batch 16 and 64 neurons reaches 94.0% in about 0.32 s, while the best configuration reaches 94.1% in about 0.07 s, which is more than four times faster. Going from the best configuration to the trade-off choice gives up 0.6 points of validation accuracy to save about 30% of the time. Beyond a point, extra training time buys almost no accuracy.
5. **Accuracy is limited by noise in the data.** Train, validation and test accuracy all stay near 94%, so the model is not overfitting, and no setting reaches 100% because the two moons overlap.

## Limits of this experiment
- The top configurations are within 0.6 points of each other, which is about the size of the run-to-run variation, so the exact ranking among them should not be over-read.
- Some configurations with 4 hidden neurons varied a lot between seeds (standard deviation up to about 4 points), so they are less reliable.
- Training times are fractions of a second and depend on the computer, so the numbers will change slightly on another machine. The order of the batch-size effect stays the same.
- A grid with 3 values per hyperparameter is coarse, and all runs use the same number of epochs.
