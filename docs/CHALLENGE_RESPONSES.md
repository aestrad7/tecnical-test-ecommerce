# E-commerce Returns Prediction: Model Evaluation Report

## Executive Summary

This report evaluates a baseline returns prediction model and proposes improvements aligned with business objectives. The baseline model proved unusable (0% recall), while our improved version with class balancing and optimized threshold achieves marginal gains but falls short of deployment requirements. Current ROI of $0.004 per customer cannot justify operational costs.

Key finding: The model lacks sufficient discriminative power. Feature engineering and architectural improvements are necessary before considering production deployment.

---

## Part 1: Baseline Model Analysis

### Model Performance

The baseline logistic regression demonstrates a critical failure pattern. While achieving 74.75% accuracy, the model predicts "no return" for every single order in the test set. This results in zero recall for the minority class—essentially, the model never identifies potential returns.

This behavior stems from severe class imbalance (75% no-returns vs 25% returns) combined with no balancing mechanism. The model exploits the imbalance to maximize accuracy by defaulting to the majority class. From a business perspective, this represents complete failure: all 505 actual returns go undetected, resulting in $9,090 in unmitigated costs.

The architecture compounds this issue. LabelEncoder introduces artificial ordering in categorical variables (Fashion → 0, Electronics → 1, Home_Decor → 2), creating spurious relationships. Additionally, the default 0.5 threshold assumes equal misclassification costs, which doesn't align with our business reality where false negatives cost 6× more than false positives.

### The Accuracy Trap

Accuracy proves meaningless here. A naive "always predict no return" classifier achieves 75% accuracy while providing zero business value. This highlights why imbalanced classification problems require different evaluation frameworks. We need metrics that account for both classes and, more importantly, their business impact.

The proper question isn't "how often is the model correct?" but rather "how much value does the model generate?" This shifts our focus from classification metrics to financial outcomes. A model with 60% accuracy but positive ROI outperforms one with 90% accuracy and negative ROI.

For deployment decisions, we should evaluate models on net savings: the difference between costs without intervention and costs with model-guided interventions. This directly measures business value and accounts for the asymmetric cost structure inherent in our problem.

---

## Part 2: Business-Aligned Approach

### Defining Success

Success means generating positive ROI through targeted interventions. The math is straightforward: an intervention costs $3 and, when successful, reduces return probability by 35%. For a $18 return cost, this yields $6.30 in expected savings per successful intervention. The intervention becomes profitable when the predicted return probability exceeds 47.6%.

However, deployment readiness requires more than break-even economics. We need sufficient margin to cover operational overhead—engineering time, monitoring infrastructure, and ongoing maintenance. This sets our target at $1.00 net savings per customer, which at 100,000 monthly orders would generate $100,000 in monthly ROI.

### Recommended Metrics

I propose a three-tier metric framework aligned with business objectives.

**Net savings** serves as the primary decision metric. This measures actual business impact: cost without model minus cost with model. The formula accounts for all outcomes—true positives, false positives, false negatives—weighted by their respective costs. Only net savings directly answers whether we should deploy the model. Our target is $1.00 per customer minimum.

**Recall** functions as a risk management metric. Since false negatives (missed returns) cost $18 versus $3 for false positives, we prioritize catching returns over avoiding wasted interventions. The 6:1 cost ratio means missing one return equals wasting six interventions. This asymmetry justifies targeting 60% recall even at the expense of lower precision. High recall ensures we capture most preventable returns.

**Precision** serves as a cost control guardrail. We need sufficient precision to prevent excessive false positive costs from overwhelming the system. However, given the cost asymmetry, we can tolerate moderate precision—even 50% precision generates positive ROI. The break-even point sits at 47.6% precision, where intervention costs equal expected savings. Our target of 55% precision provides comfortable margin above break-even while acknowledging that perfect precision isn't necessary or expected.

### Cost Trade-off Analysis

The 6:1 cost asymmetry fundamentally shapes our strategy. Missing a single return costs as much as wasting six interventions. This means we should tolerate significant false positive rates to maintain high recall.

Consider the economics at 50% precision: 100 interventions yield 50 true positives (saving $315) and 50 false positives (costing $150). Net result: $165 profit. Even with precision barely above break-even, the model generates value. This calculation reinforces that we don't need exceptional precision—we need good-enough precision combined with strong recall.

In practice, I recommend targeting 70% recall with 55% precision. This balance captures most returns while keeping false positive costs manageable. The recall target might seem aggressive, but the cost structure justifies it. We're essentially accepting that some interventions will be wasted as a necessary cost of catching high-value returns.

### Threshold Optimization Results

Our improved model with class balancing shows two distinct regimes depending on threshold selection.

At the default 0.5 threshold, we achieve 66% recall but only 32% precision. This generates 334 true positives (good) but 722 false positives (problematic). The false positives cost $2,166, which combined with other costs, yields a net loss of $1,063. Despite catching two-thirds of returns, the model destroys value because too many interventions are wasted.

The optimizer, when asked to maximize net savings, selects a much higher threshold: 0.67. At this threshold, precision improves to 52% but recall collapses to 3%. We catch only 16 of 505 returns, missing 489. The model becomes extremely conservative, barely predicting returns at all. This generates $7.80 in savings—technically positive but economically insignificant at $0.004 per customer.

This result tells us something important: the optimizer's extreme conservatism reveals model inadequacy. When the optimal threshold sits far from 0.5, it indicates the model struggles to discriminate between classes. The predicted probabilities cluster around 0.45-0.55, making the model uncertain about most orders. To get acceptable precision, it must wait for very high confidence (67%), but few predictions meet that bar.

The fundamental issue is that we cannot simultaneously achieve 60% recall and 55% precision at any threshold. High recall inevitably brings low precision, and vice versa. This isn't a threshold problem—it's a model quality problem. The features don't contain sufficient signal to reliably distinguish returns from non-returns.

---

## Deployment Assessment

Based on current performance, I recommend against deployment.

The improved model with optimal threshold generates $0.004 per customer. Scaling to 100,000 monthly orders yields $400 in monthly savings. Meanwhile, deployment costs—engineering time, monitoring infrastructure, maintenance—likely exceed $8,000 monthly. We'd lose $7,600 per month by deploying this model.

Beyond pure economics, the model fails operationally. It catches only 3% of returns, meaning 97% of actual returns go undetected. This defeats the purpose of building a returns prediction system. Even if deployment were free, a system that misses 489 of 505 returns provides minimal business value.

The threshold optimization exercise proved diagnostic rather than curative. It revealed that our model lacks the discriminative power necessary for this application. No amount of threshold tuning can compensate for a model that fundamentally cannot separate the classes.

---

## Path Forward

To achieve deployment readiness, we need substantial improvements in three areas.

**Feature engineering** should focus on capturing interaction effects and behavioral patterns. The current features—basic demographics, product attributes, and simple history—overlap heavily between returners and non-returners. We need features that capture the nuances of return behavior. For example, the interaction between previous returns and product category likely matters more than either variable alone. Someone with multiple Fashion returns behaves differently than someone with multiple Electronics returns. Similarly, the ratio of price to rating might indicate overpriced low-quality items prone to return. Behavioral flags like impulse purchases (orders placed within 7 days of previous purchase) could identify hasty decisions more likely to result in returns.

**Model architecture** needs an upgrade to capture non-linear patterns. Logistic regression assumes linear relationships between features and log-odds, but return behavior likely involves complex interactions. Tree-based models like XGBoost can naturally capture these patterns without manual feature engineering. XGBoost also handles class imbalance well through the scale_pos_weight parameter, which we can tune to prioritize recall. Random Forest with class balancing offers another viable alternative. The key is moving beyond linear assumptions to capture the true complexity of the problem.

**Validation strategy** must ensure improvements generalize. We should implement 5-fold cross-validation to verify that performance gains hold across different data splits. A separate validation set, held out from both training and final testing, helps guard against overfitting. We should also validate performance across product categories, as Fashion, Electronics, and Home_Decor may exhibit different return patterns requiring specialized treatment.

Our success criteria remain clear: 60% recall, 55% precision, and $1.00 per customer in net savings. Only when we meet all three benchmarks should we consider production deployment. Until then, the model remains a development prototype.

---

## Technical Summary

| Configuration | Recall | Precision | Net Savings | Assessment |
|--------------|--------|-----------|-------------|------------|
| Baseline (original) | 0% | — | $0 | Unusable |
| Improved (threshold=0.5) | 66% | 32% | -$1,063.80 | Destroys value |
| Optimized (threshold=0.67) | 3% | 52% | +$7.80 | Not viable |

The baseline with class balancing shows we can achieve recall, but precision remains insufficient for profitability. The optimizer's preference for extreme conservatism indicates the model needs fundamental improvements, not just better tuning.

---

## Conclusions

This evaluation reveals several important lessons about building ML systems for imbalanced problems with asymmetric costs.

First, class imbalance without proper handling renders models useless. The baseline's 0% recall demonstrates this clearly. Second, accuracy is the wrong metric for imbalanced problems—we need business-aligned metrics like net savings. Third, threshold optimization cannot fix fundamentally weak models; it can only find the best bad option among poor choices. Fourth, cost asymmetry matters: our 6:1 cost ratio means we should prioritize recall over precision. Finally, a technically functional model (positive ROI) isn't necessarily deployable if the ROI is too small to justify operational costs.

The current model, while an improvement over the baseline, doesn't meet deployment standards. The next iteration should focus on richer features and more powerful architectures. With these improvements, we can likely achieve the 60/55 recall/precision target necessary for meaningful business impact.
