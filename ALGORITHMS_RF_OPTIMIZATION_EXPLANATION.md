# Technical and Mathematical Explanation of AI Algorithms for RAN-OPS RF Optimization

This document explains how the three implemented AI / Computational Intelligence algorithms are used in the RAN-OPS platform for 5G TEMS Pocket drive-test analysis, RF optimization, and troubleshooting.

Implemented algorithms:

1. Random Forest Classifier
2. Neural Network / Multi-Layer Perceptron (MLP) Classifier
3. Support Vector Machine (SVM) Classifier

---

## 1. Input Feature Vector

Each drive-test measurement sample is represented as a feature vector:

```text
x_i = [Operator, Network_Mode, Band, RSRP, RSRQ, SINR, DL_Throughput, UL_Throughput, Latency, Jitter]
```

The target variable is:

```text
y_i = Quality_Class
```

Where:

```text
Quality_Class ∈ {Excellent, Good, Fair, Poor}
```

The learning task is:

```text
f(x_i) -> y_i
```

This means the system learns the relationship between RF/KPI patterns and network quality class.

---

## 2. Preprocessing Mathematics

### 2.1 StandardScaler for Numerical KPIs

Numerical RF/KPI features are standardized using z-score normalization:

```text
z = (x - μ) / σ
```

Where:

- x = original KPI value
- μ = mean of the feature
- σ = standard deviation of the feature
- z = standardized value

This is important because RSRP may be around -80 to -120 dBm, throughput may be 0 to 600 Mbps, and latency may be 10 to 100 ms. Scaling prevents one large-range feature from dominating the model.

### 2.2 One-Hot Encoding for Categorical Features

Categorical features such as Operator, Network_Mode and Band are converted into binary variables.

Example:

```text
Operator A -> [1, 0]
Operator B -> [0, 1]
```

This allows the ML models to use categorical telecom fields in numerical form.

---

## 3. Random Forest Classifier

### 3.1 Mathematical Idea

Random Forest is an ensemble of many decision trees. If there are T trees, each tree gives a class prediction:

```text
h1(x), h2(x), h3(x), ..., hT(x)
```

The final prediction is selected by majority voting:

```text
ŷ = mode(h1(x), h2(x), ..., hT(x))
```

Example:

```text
Tree 1 -> Good
Tree 2 -> Good
Tree 3 -> Fair
Tree 4 -> Good
Tree 5 -> Poor
Final prediction -> Good
```

### 3.2 Decision Tree Splitting

Each decision tree splits the data using rules that reduce impurity. For classification, a common impurity measure is Gini impurity:

```text
Gini = 1 - Σ p_k²
```

Where:

- p_k = proportion of samples belonging to class k at a node

A split is selected when it reduces impurity and separates the quality classes more clearly.

Example RF-style rule:

```text
If RSRP < -110 and SINR < 5 -> Poor
If RSRP > -95 and SINR > 18 and DL_Throughput > 250 -> Good or Excellent
```

### 3.3 How Random Forest Helps RF Optimization

Random Forest helps RF optimization because 5G RF troubleshooting is often threshold-based.

Examples:

- Low RSRP usually indicates weak coverage or a coverage hole.
- Low SINR with acceptable RSRP indicates interference, overlap, or poor dominance.
- Low throughput with good RSRP and SINR indicates congestion, scheduler, QoS, or backhaul issue.
- High latency or jitter indicates transport/core/service path issue.

Random Forest is strong for tabular RF KPI data because it can learn rule-like patterns naturally. It also provides a strong benchmark model for classifying each drive-test point into Excellent, Good, Fair, or Poor.

### 3.4 RF Troubleshooting Contribution

Random Forest supports troubleshooting by:

- Classifying each GPS point by quality class.
- Highlighting Poor/Fair locations for engineering investigation.
- Supporting feature importance analysis, for example whether SINR or RSRP is driving degradation.
- Helping prioritize optimization work items along the drive-test route.

---

## 4. Neural Network / MLP Classifier

### 4.1 Mathematical Idea

The Neural Network used in this project is a Multi-Layer Perceptron. It learns non-linear relationships between RF KPIs and network quality.

The input vector is:

```text
x = [x1, x2, ..., xm]
```

The first hidden layer is calculated as:

```text
z1 = W1x + b1
```

Then ReLU activation is applied:

```text
a1 = ReLU(z1)
```

The ReLU function is:

```text
ReLU(z) = max(0, z)
```

The second hidden layer is:

```text
z2 = W2a1 + b2
```

```text
a2 = ReLU(z2)
```

The output layer produces class probabilities using Softmax:

```text
P(y=k|x) = e^(zk) / Σ e^(zj)
```

The predicted class is:

```text
ŷ = argmax P(y=k|x)
```

### 4.2 Model Configuration

The implemented MLP configuration is:

```text
Hidden layers: 64 neurons + 32 neurons
Activation: ReLU
Optimizer: Adam
Learning rate: adaptive
Maximum iterations: 1500
```

### 4.3 Loss Function

For multi-class classification, the neural network minimizes cross-entropy loss:

```text
L = -Σ y_k log(ŷ_k)
```

Where:

- y_k = actual class label
- ŷ_k = predicted probability for class k

If the model gives high probability to the correct quality class, the loss becomes smaller.

### 4.4 Adam Optimizer

Adam updates neural network weights using moving averages of gradients:

```text
m_t = β1m_(t-1) + (1 - β1)g_t
```

```text
v_t = β2v_(t-1) + (1 - β2)g_t²
```

```text
W_t = W_(t-1) - α * m_hat_t / (sqrt(v_hat_t) + ε)
```

Adam helps the model converge more smoothly than a fixed simple gradient descent update.

### 4.5 How Neural Network Helps RF Optimization

The Neural Network is useful because RF degradation may not always follow one simple rule. Multiple KPI combinations can cause poor user experience.

Examples:

- Medium RSRP + low SINR + high jitter may still cause poor service.
- Good RSRP + fair SINR + low throughput may indicate load or scheduler issue.
- LTE fallback + high latency + low throughput may indicate mobility or 5G continuity issue.

The MLP can learn non-linear interactions among RSRP, RSRQ, SINR, throughput, latency, and jitter.

### 4.6 RF Troubleshooting Contribution

The Neural Network supports troubleshooting by:

- Learning complex multi-KPI degradation patterns.
- Detecting quality degradation that may not be obvious from a single KPI.
- Providing a comparison against Random Forest to validate whether the RF pattern is simple/threshold-based or more complex/non-linear.
- Supporting future extension to larger datasets, time-series KPI prediction, and anomaly detection.

---

## 5. Support Vector Machine / SVM Classifier

### 5.1 Mathematical Idea

Support Vector Machine tries to find the best decision boundary between classes. For a binary case, the separating hyperplane is:

```text
w · x + b = 0
```

The class decision is:

```text
y = sign(w · x + b)
```

SVM tries to maximize the margin between classes. The margin is related to:

```text
2 / ||w||
```

So SVM solves an optimization problem:

```text
minimize 1/2 ||w||²
```

subject to:

```text
y_i(w · x_i + b) ≥ 1
```

For real data where perfect separation is difficult, soft-margin SVM introduces slack variables ξ:

```text
minimize 1/2 ||w||² + CΣξ_i
```

subject to:

```text
y_i(w · x_i + b) ≥ 1 - ξ_i
```

Where:

- C controls the penalty for misclassification.
- Larger C means fewer training errors but possible overfitting.
- Smaller C gives a smoother boundary but may allow more errors.

### 5.2 RBF Kernel

The project uses an RBF kernel because RF quality boundaries are not always linear.

The RBF kernel is:

```text
K(x_i, x_j) = exp(-γ ||x_i - x_j||²)
```

This allows SVM to separate non-linear patterns in a higher-dimensional space.

### 5.3 Multi-Class Classification

Because the quality classes are Excellent, Good, Fair, and Poor, SVM handles this as a multi-class classification problem using one-vs-one or one-vs-rest internally depending on the library implementation.

The final predicted class is the class with the strongest decision score.

### 5.4 How SVM Helps RF Optimization

SVM helps RF optimization by creating clear separation boundaries between network quality regions.

Examples:

- Poor quality region may contain samples with low RSRP, low SINR, low throughput, and high latency.
- Good quality region may contain samples with stronger RSRP, higher SINR, and stable throughput.
- Fair quality region may sit between Good and Poor and is often important for preventive optimization.

SVM is useful for identifying borderline samples that are close to a decision boundary. These samples are important in RF optimization because they may become Poor during busy hour, mobility, indoor penetration loss, or interference changes.

### 5.5 RF Troubleshooting Contribution

SVM supports troubleshooting by:

- Separating RF quality classes with maximum margin.
- Detecting borderline RF samples that may require proactive optimization.
- Providing another validation model against Random Forest and Neural Network.
- Helping identify whether network quality classes are clearly separable from the collected KPIs.

---

## 6. How the Three Algorithms Help RF Optimization Together

The three algorithms provide complementary views:

| Algorithm | Technical Strength | RF Optimization Benefit |
|---|---|---|
| Random Forest | Learns decision-tree rules and works well with tabular data | Strong for threshold-based RF troubleshooting |
| Neural Network / MLP | Learns non-linear KPI interactions | Useful for complex degradation patterns |
| SVM | Finds maximum-margin class boundaries | Useful for separating borderline Good/Fair/Poor samples |

Together, the models help the engineer answer:

1. Is the drive-test point Excellent, Good, Fair, or Poor?
2. Which operator has better RF/QoE performance?
3. Which areas are weak and need optimization?
4. Is the problem likely coverage, interference, capacity, latency, or mobility?
5. Which optimization action should be prioritized?

---

## 7. End-to-End Technical Flow

The complete flow is:

```text
TEMS Pocket CSV
      ↓
Data Cleaning + Unit Conversion
      ↓
StandardScaler + OneHotEncoder
      ↓
Feature Matrix X and Target y
      ↓
Train Random Forest + Neural Network + SVM
      ↓
Predict Quality Class
      ↓
Detect Problem Type using RF Expert Rules
      ↓
Generate Optimization Recommendation
      ↓
AI Chatbot + PDF Report
```

Mathematically:

```text
X_processed = Preprocess(X)
```

```text
ŷ_RF = RandomForest(X_processed)
```

```text
ŷ_MLP = NeuralNetwork(X_processed)
```

```text
ŷ_SVM = SVM(X_processed)
```

```text
Problem_Type = RuleEngine(RSRP, RSRQ, SINR, Throughput, Latency, Jitter, Network_Mode)
```

```text
Optimization_Action = RecommendationEngine(Problem_Type)
```

---

## 8. Report-Ready Summary

The system trains three computational intelligence models to classify 5G RF drive-test samples into Excellent, Good, Fair, and Poor quality classes. Random Forest uses multiple decision trees and majority voting, making it suitable for threshold-based RF troubleshooting. The Neural Network / MLP uses hidden layers, ReLU activation, Softmax output, and Adam optimization to learn non-linear relationships between RF KPIs and quality classes. The SVM classifier uses a maximum-margin decision boundary and RBF kernel to separate non-linear RF quality regions. Together, these models support RAN optimization by classifying poor-quality locations, validating degradation patterns, comparing operator performance, and guiding optimization actions such as coverage improvement, interference reduction, capacity expansion, latency troubleshooting, and mobility tuning.
