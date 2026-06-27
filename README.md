# RAN-OPS Platform Development: AI / LLM Implications

## Project Summary

This is an end-to-end prototype for a **5G RAN-OPS Platform**. It analyzes TEMS Pocket-style RF/drive-test data for two 5G operators, classifies network quality, detects likely RF/QoS problem types, and suggests optimization actions.

The system now implements:

- Operator A vs Operator B drive-test comparison
- TEMS Pocket-style CSV upload
- 5G RF KPI cleaning and preprocessing
- Quality classification: Excellent, Good, Fair, Poor
- Problem classification: Coverage, Interference, Congestion, Mobility/Fallback, Latency, Normal
- **Random Forest Classifier**
- **Neural Network / Multi-Layer Perceptron Classifier**
- **Support Vector Machine / SVM Classifier**
- Rule-based RF expert system
- QoE scoring algorithm
- Optimization recommendation engine
- **Automatic AI chatbot inside the Streamlit dashboard**
- Optional LLM prompt generation for external ChatGPT/Ollama use
- CSV output for reports

---

## Folder Structure

```text
RAN_OPS_PLATFORM/
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── ALGORITHMS_RF_OPTIMIZATION_EXPLANATION.md
│
├── data/
│   ├── sample_operator_a_tems.csv
│   └── sample_operator_b_tems.csv
│
├── outputs/
│   ├── cleaned_drive_test_data.csv
│   ├── operator_comparison.csv
│   ├── classification_report.txt
│   ├── classification_report_random_forest.txt
│   ├── classification_report_neural_network.txt
│   ├── classification_report_svm.txt
│   ├── confusion_matrix.png
│   ├── confusion_matrix_random_forest.png
│   ├── confusion_matrix_neural_network.png
│   ├── confusion_matrix_svm.png
│   ├── model_comparison.csv
│   ├── optimization_recommendations.csv
│   └── RAN_OPS_5G_AI_Optimization_Report.pdf
│
└── src/
    ├── __init__.py
    ├── ai_chatbot.py
    ├── labeling.py
    ├── llm_prompt.py
    ├── model.py
    ├── preprocessing.py
    ├── recommendation_engine.py
    ├── report_generator.py
    └── sample_data.py
```

---

## 1. Installation Guide for Windows

Open PowerShell inside the project folder:

```powershell
cd C:\Users\YOUR_NAME\Desktop\RAN_OPS_PLATFORM
```

Create a virtual environment:

```powershell
py -m venv venv
```

Activate the virtual environment:

```powershell
.\venv\Scripts\activate
```

Install required libraries:

```powershell
pip install -r requirements.txt
```

---

## 2. Run the Command-Line AI/ML Pipeline

```powershell
py main.py
```

This will:

1. Load Operator A and Operator B sample TEMS-style CSV files.
2. Clean RF and QoS data.
3. Create quality labels.
4. Classify problem type.
5. Train a **Random Forest Classifier**.
6. Train a **Neural Network / MLP Classifier**.
7. Train a **Support Vector Machine / SVM Classifier**.
8. Save model results, confusion matrices, and reports in the `outputs/` folder.
9. Generate a professional PDF report in `outputs/RAN_OPS_5G_AI_Optimization_Report.pdf`.

---

## 3. Run the Dashboard

```powershell
streamlit run app.py
```

If `streamlit` is not recognized, use:

```powershell
python -m streamlit run app.py
```

Then open the local URL shown in PowerShell, usually:

```text
http://localhost:8501
```

---

## 4. Dashboard Pages

The Streamlit dashboard contains:

1. **Overview** — project flow, operator cards, KPI snapshot.
2. **Operator Benchmark** — compares RSRP, SINR, throughput, latency, QoE, and poor samples.
3. **RF Map** — shows GPS route points.
4. **AI Models** — trains and compares Random Forest, Neural Network/MLP, and SVM.
5. **Optimization** — lists detected problems and recommended RAN optimization actions.
6. **PDF Report** — exports a professional PDF report with full results and predictive way-forward section.
7. **AI Chatbot** — automatic in-dashboard RAN optimization assistant.

---

## 5. Implemented AI / CI Algorithms

### 5.1 Random Forest Classifier

Used for RF quality classification. It predicts:

```text
Excellent, Good, Fair, Poor
```

Input features:

```text
Operator, Network_Mode, Band, RSRP, RSRQ, SINR, DL_Throughput, UL_Throughput, Latency, Jitter
```

### 5.2 Neural Network / MLP Classifier

A feed-forward artificial neural network is implemented using `MLPClassifier`.

Configuration:

```text
Hidden layers: 64 neurons + 32 neurons
Activation: ReLU
Optimizer: Adam
Learning rate: adaptive
Maximum iterations: 1500
```

The neural network learns non-linear relationships between RF KPIs and network quality.

### 5.3 Support Vector Machine / SVM Classifier

A Support Vector Machine classifier is implemented using `SVC`.

Configuration:

```text
Kernel: RBF
C: 2.0
Gamma: scale
Class weight: balanced
Probability output: enabled
```

The SVM model finds maximum-margin decision boundaries between RF quality classes. The RBF kernel helps the model separate non-linear Good/Fair/Poor patterns in the processed KPI space.

### 5.4 Preprocessing Algorithms

- **StandardScaler** for numerical RF/KPI values.
- **OneHotEncoder** for categorical fields such as Operator, Network Mode, and Band.

### 5.5 Rule-Based Expert System

Used for RF problem detection:

```text
Coverage Issue
Interference / Poor Quality Issue
Congestion / Capacity Issue
Mobility / 5G Fallback Issue
Latency / Transport Issue
Normal
```

### 5.6 QoE Scoring Algorithm

The platform calculates a simple Quality of Experience score using:

```text
QoE Score = 30% RSRP + 30% SINR + 25% DL Throughput + 15% Latency
```

### 5.7 Automatic AI Chatbot

The chatbot is implemented in:

```text
src/ai_chatbot.py
```

It can answer questions such as:

```text
Which operator is better?
Summarize the network status.
Explain the selected poor sample.
What is the optimization way forward?
How to improve throughput?
What should we do for coverage issue?
What are the quality thresholds?
```

Important note: this chatbot is an **offline dashboard AI assistant**. It does not require OpenAI API, Gemini, Claude, or Ollama. It uses the loaded drive-test data, RF rules, QoE score, problem labels, and optimization engine.

---

## 6. Professional PDF Report Export

The dashboard includes a **PDF Report** tab. This tab generates a complete professional report from the current loaded data. It includes:

- Executive summary and test scope
- Operator A vs Operator B KPI benchmark
- RF quality class distribution
- Problem type distribution
- Random Forest, Neural Network / MLP, and SVM results
- Confusion matrix charts
- Optimization recommendations sorted by priority
- Detailed processed drive-test data appendix
- Final predictive optimization outlook and way-forward section

To generate the report:

1. Run the dashboard:

```powershell
streamlit run app.py
```

2. Open the **PDF Report** tab.
3. Enter the report title, prepared-by name, route/market name, and executive notes.
4. Keep **Include detailed processed drive-test data appendix** checked if you want the dataset inside the PDF.
5. Click **Generate professional PDF report**.
6. Click **Download PDF report**.

The command-line runner also generates this file automatically:

```text
outputs/RAN_OPS_5G_AI_Optimization_Report.pdf
```

The final predictive section is not a guaranteed forecast. It is an engineering outlook based on current RF KPIs, QoE score, priority, problem category, and optimization rules. It should be validated with repeat drive testing and OSS/network counters.


---

## 7. Expected TEMS Pocket CSV Format

The system expects CSV data with these columns, or similar names:

```text
Timestamp, Operator, Latitude, Longitude, Network_Mode, Band, PCI, Cell_ID,
RSRP, RSRQ, SINR, RSSI, DL_Throughput, UL_Throughput, Latency, Jitter
```

The system can also understand common alternative names such as:

- `lat` → `Latitude`
- `lon` or `lng` → `Longitude`
- `nr_rsrp` or `ss_rsrp` → `RSRP`
- `nr_rsrq` or `ss_rsrq` → `RSRQ`
- `nr_sinr` or `ss_sinr` → `SINR`
- `dl_throughput_mbps` → `DL_Throughput`
- `latency_ms` or `ping_ms` → `Latency`

---

## 8. Optimization Logic

### Coverage Issue

Detected when RSRP is very low.

Suggested actions:

- Check antenna azimuth
- Check mechanical/electrical tilt
- Check shadowing and blockage
- Check coverage hole
- Consider small cell, repeater, or new site

### Interference / Poor Quality Issue

Detected when RSRP is acceptable but SINR/RSRQ is poor.

Suggested actions:

- Review PCI planning
- Check overshooting cells
- Tune antenna tilt and azimuth
- Review beam configuration
- Reduce unnecessary overlap

### Congestion / Capacity Issue

Detected when RF is acceptable but throughput is low.

Suggested actions:

- Check PRB utilization
- Check active user load
- Check scheduler and QoS policy
- Check backhaul capacity
- Consider carrier addition, sector split, or small cell

### Mobility / 5G Fallback Issue

Detected when LTE fallback or unstable 5G continuity is observed.

Suggested actions:

- Check neighbor relation
- Check handover threshold
- Check time-to-trigger
- Check missing neighbor
- Check PCI confusion
- Check 5G-LTE interworking

### Latency / Transport Issue

Detected when latency is high.

Suggested actions:

- Check backhaul delay
- Check core path
- Check routing
- Check QoS profile
- Check test server distance

---

## 9. How to Use Real TEMS Pocket Logs

1. Export TEMS Pocket measurement results as CSV.
2. Open the dashboard:

```powershell
streamlit run app.py
```

3. Turn off **Use sample two-operator data**.
4. Upload the TEMS CSV files.
5. Review operator comparison, map view, AI model result, optimization recommendations, and chatbot answers.

---

## 10. Suggested Report Screenshots

Use these screenshots for the assignment report:

1. PowerShell showing `py main.py` successful output.
2. Streamlit dashboard home page.
3. Dataset overview table.
4. Operator comparison table.
5. RF map view.
6. AI Models page showing Random Forest, Neural Network, and SVM accuracy.
7. Classification report and confusion matrix.
8. Optimization recommendation table.
9. AI Chatbot page with question and answer.
10. PDF Report tab with generated report preview.
11. Downloaded professional PDF report.
12. Downloaded CSV output file.


---

## 11. Technical Algorithm Explanation

A detailed mathematical and RF-optimization explanation is included in:

```text
ALGORITHMS_RF_OPTIMIZATION_EXPLANATION.md
```

This document explains:

- Random Forest majority voting and Gini impurity
- Neural Network / MLP hidden layers, ReLU, Softmax, cross-entropy, and Adam optimizer
- SVM maximum-margin hyperplane, soft margin, and RBF kernel
- How each algorithm supports RF troubleshooting and optimization

---

## 12. Note About Logos and Trademarks

The frontend uses clean text-based brand badges instead of bundling official company logo image files. For academic/demo use, this avoids distributing trademarked logo assets without permission. If your instructor or organization allows official logos, you can replace the text badges in `app.py` with approved logo image files in an `assets/` folder.
