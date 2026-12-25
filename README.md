# Elevator maintenance risk classification

How reliably can a classifier distinguish low, medium and high maintenance risk when sensor readings are noisy?

I generated 10,000 synthetic readings for ball bearing condition, vibration and humidity. Each risk class has its own sensor ranges. I added Gaussian noise to make the classes overlap, then compared a random forest with logistic regression and a decision tree.

## Results

The saved notebook run used a 70/30 split and five-fold cross-validation for random forest tuning. On 3,000 synthetic test examples, the random forest reached **98% accuracy** and logistic regression reached **97%**. Of 722 high-risk examples, the forest classified 713 as high and nine as medium.

The generator defines the risk labels. These scores measure how well the model recovers those rules under noise. Predicting actual failures would require real sensor histories paired with maintenance records.

## Run the experiment

From the repository root, install the dependencies in a Python environment.

```sh
python -m pip install jupyterlab numpy pandas scikit-learn lazypredict joblib
jupyter lab
```

1. [Synthetic Dataset Generation](Synthetic%20Dataset%20Generation.ipynb) creates the CSV. Skip this step to use the included data.
2. [Model Building](Model%20Building.ipynb) adds noise, compares classifiers, tunes the forest and saves it as `synthetic_risk_model.pkl`. The final cell predicts a sample’s risk. The encoded labels are `0 = High`, `1 = Low` and `2 = Medium`.

Results can vary because the noise is sampled without a fixed seed.
