## 7. Classification Model (AdaBoost)

### 7.1 Classification Overview
An additional sub-task of the project involves using the constructed features to determine if we could construct a model capable of classifying whether the realized volatility of the future time horizon `rv_{H}` of interest will be in the top decile (top 10%) of all realized volatility periods over a specified time horizon in the realized distribution. As part of doing so, we used the features we constructed earlier (100+ across both raw features from the data cleaning procedures, paired with a variety of features produced from transforms of those raw features) to develop such a classifier using the AdaBoost framework (Freund & Schapire, 1997)*.

For our classifier to be useful, we need to predict the labels of the realized volatility interval, either representing being "Yes" or "No" to the question of whether the realized volatility over that future interval will be in the top decile of the historical distribution. This type of problem involves predicting the labels (with hopefully a high degree of accuracy, which we will measure later), and while the labels themselves are binary (represented as True or False, or "Yes" or No", or even 1 or 0), we will later use probabilities derived from our model to evaluate how well we can predict the labels in an effort to produce a series of metrics that we will use to evaluate our model's performance. The following sections and results illustrate our process in completing the classification task. For this part of the project, as well as all other parts of the project, we used AI, as well as our knowledge and experiences to complete our work. In addition, this analysis and implementation may include AI contributions. Please see our citations and disclosures (including for AI).

### 7.2 Classification Problem Description
In order to create useful classifier, we first need to outline the classification problem. The main goal is to classify if the realized volatility target over an interval of $H$ minutes is in the top decile (top 10%) of the historical distribution.

To evaluate this label and determine if an observation qualifies for this label, which we have described above, we had to critically think about how to set up the quantile threshold while still avoiding lookahead bias. Our original idea was to set a threshold for each data partition, including separately for training and validation sets. However, after AI assistance and discussion, we realized that this approach may introduce lookahead bias. As we've learned (either in class or in other experiences), lookahead bias is where the model or the data fed to the model has access to information that is part of the future, and thus allows the model to cheat and "look ahead" at the future data. Based on this concern, we switched to a paired approach, where we set the threshold for the upper decile based on the training data, and then use that threshold for both fitting the model on the training data and the validation to avoid lookahead bias.

In a more detailed sense, AdaBoost, as described in class, (in this implementation, using a collection of decision trees with a max depth of 1) starts with an initialization, then iteratively builds one weak learner after another using "focus/attention." This means that after the first weak learner is constructed based on the constraints, the error is scored and the two new types of weights (both for the classifier as part of the sum of all classifiers to make the ensemble classifier and the actual weights for each observation based on the current iteration's classification performance for the purpose of classifying each observation with weighted importance in the next iteration) are computed. Both types of weights are computed as each decision tree is constructed. The central strength of AdaBoost is its ensemble framework, where each subsequent tree is trained using the weighted observations so that the next iteration pays extra attention to the classification of observations that it missed in the last iteration. Additionally, another set of weights allows for the ensemble (final) classifier to be computed as the sum of all the decision trees made by the method. The weights are computed in such a way that more "successful" or better-performing classifiers are weighted more than worse-performing classifiers in the final ensemble classification output.

For the specific AdaBoost implementation, we chose a max depth for each decision tree classifier of 1 split in order to limit the computations and time necessary to complete the training. We also limited the number of trees to a maximum of 50 trees per model for a similar reason. We also fixed a random seed for reproducibility. We also chose a learning rate as a test value of 0.05 based on AI assistance. With more time and resources, we recommend testing and tuning the models by adjusting these parameters in hopes of obtaining better performance.

As part of the implementation design, we had to process the data further from the original clean dataset to fit the AdaBoost implementation. Specifically, we had to add the classification labels, namely the prediction label indicating whether a realized volatility over a horizon is part of the top decile for its historical distribution, as well a flag for identifying high-volatility regions to slice the validation data for the prescribed volatility-regime validation comparisons instructed in the project overview handout.

After we cleaned the data, we implemented the AdaBoost model across each combination of the following componenets:
* AdaBoost model for each of the following intervals ($H$): 5 minutes, 15 minutes, and 30 minutes
* AdaBoost model for each of the assets (there are 17 total assets in the project)
* AdaBoost model for each of the 4 folds (training and validation) outlined in the project instructions

As our AI reveiw pointed out, some

Each of these implementations quickly combined into a large series of component combinations. Therefore, we made sure that our data implementation helped provide the correct training and validation data for each of the model implementations. After we created this pipeline, we trained and validated the AdaBoost model across each of the folds in order to prepare to calculate our performance metrics. We used special computing to make the code run faster.

We ran the implementation (which is available in our repository) to produce results for the purpose of compariosn and evaluation.

### 7.3 Model and Metrics
Using our vast repository of features, we were able to implement a model of AdaBoost to predict whether the realized volatility was in the top decile of the historical distribution, as mentioned above. We visualize three important metrics reported on based on four separate validation subtypes: of high/low volatility periods and afternoon/morning day parts. We used the follow 3 metrics instructed from the project outline, which we researched using AI to understand and implement them:
* **Precision-Recall Area Under Curve:** According to previous class and AI assistance, this is the area under the plot in a unit square of the graph that is created when precision ($\frac{TP}{TP+FP}$) plotted against recall ($\frac{TP}{TP+FN}$). We want to maximize the area under this generate curve due to seeking high precision and recall, although they may be found to have a tradeoff relationship when tuning the model by balancing our ability to reduce False Negatives and False Positives (usually at a tradeoff). With AI support, to match our earlier work, we used the average precision measure through the sklearn implementation as a measure for the area under the precision-recall curve. This average PR-AUC calculation evaluates a metric for the AUC by taking the average change in precision for a given recall as a method of calculating the AUC, which we chose in favor of the default implementation of the PR-AUC, which uses a trapezoidal sum that AI warned may overestimate the true AUC.
* **Precision:** As explained in the preceding metric, precision is calculated with the following formula: ($\frac{TP}{TP+FP}$)
* **Recall (Specifically For High-Volatility Periods):** According to AI research and previous classes, this is the same recall definition ($\frac{TP}{TP+FN}$) as explained earlier, but specifically for high-volatility periods that are identified and flagged in the dataset as part of additional data cleaning done for the AdaBoost implementation (which is detailed earlier). For the purpose of this evaluation, we define high-volatility periods to be the upper decile (top 10%) of the historical distribution of the realized volatility on a 60-minute basis through AI assistance.
* **Calibration:** According to AI research and previous classes, this metric compares the predicted probability that we assign each model output with the true proportion of labels for a given range. In this implementation though AI assistance, we decided to use the Brier score (Brier, 1950)*, which is the average squared error between the prediction probability given to each observation and the actual label of the observation.

For the AdaBoost performance and evaluation, we only used the 4 provided training/validation expanding window folds, since we used the "lockbox" approach to secure the final train/test data from the models in our pipeline.

### 7.4 AdaBoost Classification Results

After designing and implementing our AdaBoost model, we provide our performance of the constructed AdaBoost classifier below, with performance explained via the tables below. Due to our data-handling procedure and implementation, we cautiously removed many rows from the dataset specifically cleaned for the AdaBoost implementation. For this reason, we only evaluate and report metrics on observations present in the AdaBoost model to make a relatively more valid comparison. We also provide the following main takeaways from the experiment results, compared to our other classification methodologies:

**Table 7.1.** 4-Fold Validation Top-Decile PR-AUC, For All 17 Assets Only On Rows Present In The AdaBoost Implementation

| $H$ | Matched $n$ (coverage) | Baseline Model | Lasso | Wave 3 | Wave 4 | Blend-3 | AdaBoost |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 402,938 (74.90%) | 0.2929 | 0.4379 | 0.4536 | 0.4552 | 0.4548 | **0.2282** |
| 15 | 402,278 (78.92%) | 0.4699 | 0.6107 | 0.6117 | 0.6112 | 0.6188 | **0.3451** |
| 30 | 401,288 (85.86%) | 0.5941 | 0.6873 | 0.6797 | 0.6862 | 0.6922 | **0.4476** |

**Table 7.2.** AdaBoost Performance Metrics At $p \ge 0.5$, For All 17 Assets Only On Rows Present In The AdaBoost Implementation.

| $H$ | Base Rate | Recall | Precision | Flag Rate | Brier |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.0342 | 0.0037 | 0.1052 | 0.0012 | 0.0438 |
| 15 | 0.0306 | 0.1915 | 0.4439 | 0.0132 | 0.0408 |
| 30 | 0.0316 | 0.2168 | 0.6941 | 0.0099 | 0.0395 |

Overall, we see that AdaBoost **does not improve the classification result**. With AI assistance and review, we've identified the following key points:

From this performance, we see that AdaBoost did not perform well on the classification task. In fact, AdaBoost performed worse than the baseline across all 3 time horizons: 5 minutes, 15 minutes, and 30 minutes. Specifically, its PR-AUC (which we calculated using the average methodology, as described above) is below even the Historical Baseline Model we constructed in the project at every horizon and far below the other constructed models. In collaboration with an AI review, it's important to note that since the labels are applied according to the training upper decile for the classification, the actual rate of correct proportions is below 10% in the validation set. Additionally, even though the flag rate is extremely low, the precision does not reflect the model's selectiveness, since we would expect a very selective model to have high precision due to have very few False Positives mixed with the True Positives as a benefit of being selective (since precision is ($\frac{TP}{TP+FP}$)).

The result is therefore a useful comparison demonstrating that AdaBoost, at least in this configuration, is not a suitable classifier for predicting if `rv_{H}`, the upper decile of the realized volatility over a future interval, is part of the upper decile of its historical distribution. Plausible contributors include the low maximum depth parameter for each tree, low total tree count in the ensemble, learning rate choice, per-asset sample limits caused by the common-row filtering, as explained earlier; isolating those causes would require more adjustments and tuning that is not conducted in this project. For these reasons (most notably the poor performance), AdaBoost is not integrated into our main project evaluation and model discussion.

For more details and codes, please see our project GitHub. Please note that this implementation and analysis may have been assisted with AI, including AI inputs and outputs.

### 7.5 Classification Performance Review
Overall, we were able to implement a basic AdaBoost model to attempt to answer our classification problem regarding the upper decile of the realized volatility metrics. However, the AdaBoost implementation performed quite poorly, especially in comparison to both the baseline and the other models we implemented. It is important to note that this model was untuned, and therefore as a future proposal, we recommend to conduct further experiments to tune AdaBoost so that we could increase the performance of the implementation with the goal of at least performing better than the baseline, or optimistically, better than the other tuned models we've created.

Note: AI assisted with citations for Freund & Schapire, 1997 and Brier, 1950.
