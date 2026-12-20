# Rural Infrastructure Analysis

**College:** Maharaja Institute of Technology Mysore  
**Course:** Data Science (`M23BCA503`)  
**Department:** Computer Science and Engineering (Artificial Intelligence)  
**Semester:** V Semester  
**Academic Year:** 2026–2027  

---

## 1. Project Overview
This Data Science mini-project analyzes village-level public infrastructure availability in **Simdega District, Jharkhand**, using the District Census Handbook (DCHB) Village Amenities dataset (`DCHB_Village_Amenities-JHARKHAND-Simdega-367.csv`).

> **Important Historical Note:** The `Reference Year` recorded inside the dataset is **2009**. All statistics, charts, and machine learning findings reflect **historical 2009 conditions** and must **not** be interpreted as current-day conditions.

---

## 2. Dataset Information & Source
- **Original Raw Filename:** `01_Dataset/DCHB_Village_Amenities-JHARKHAND-Simdega-367.csv` (preserved unchanged, 450 villages × 396 columns)
- **Cleaned Dataset:** `01_Dataset/cleaned_dataset.csv` (450 villages × 74 standardized columns; 449 inhabited villages + 1 uninhabited village named *Kusumdegi*)
- **Metadata File:** `01_Dataset/dataset_source.txt`
- **Original Source URL Status:** The exact original download URL for this CSV file is **not** present in the local project files and therefore cannot be verified automatically. If your college submission requires a direct source URL, please add the exact portal URL from which you downloaded `DCHB_Village_Amenities-JHARKHAND-Simdega-367.csv`.

---

## 3. Folder Structure
```text
Rural_Infrastructure_Analysis/
├── 01_Dataset/
│   ├── DCHB_Village_Amenities-JHARKHAND-Simdega-367.csv   # Original raw data (unchanged)
│   ├── cleaned_dataset.csv                                # Cleaned & decoded dataset
│   └── dataset_source.txt                                 # Dataset metadata & source note
├── 02_Jupyter_Notebooks/
│   ├── 01_Problem_Definition_and_Data_Collection.ipynb
│   ├── 02_Data_Preparation.ipynb
│   ├── 03_Statistical_Analysis.ipynb
│   ├── 04_Exploratory_Data_Analysis.ipynb
│   ├── 05_Feature_Engineering_and_Selection.ipynb
│   ├── 06_Machine_Learning.ipynb
│   ├── 07_Model_Evaluation.ipynb
│   └── 08_Interpretation_and_Conclusion.ipynb
├── 03_Source_Code/
│   ├── data_preprocessing.py                              # Data cleaning module
│   ├── visualization.py                                   # EDA chart generator
│   └── model_training.py                                  # Leak-free ML & clustering pipeline
├── 04_Visualizations/
│   ├── histograms.png
│   ├── boxplots.png
│   ├── scatterplots.png
│   └── correlation_heatmap.png
├── 05_Model_Results/
│   ├── evaluation_metrics.csv
│   └── model_results.txt
├── 06_Project_Report/
│   ├── Mini_Project_Report.docx
│   └── Mini_Project_Report.pdf
├── 07_Presentation/
│   └── Mini_Project_Presentation.pptx
├── README.md
└── requirements.txt
```

---

## 4. Installation Instructions (Windows / PowerShell)
Open a terminal (PowerShell or Command Prompt) inside the `Rural_Infrastructure_Analysis` folder and install the required Python packages:

```powershell
python -m pip install -r requirements.txt
```

---

## 5. How to Run the Project in Jupyter Notebook (Beginner Guide)
1. Open PowerShell or Command Prompt inside the `Rural_Infrastructure_Analysis` folder:
   ```powershell
   cd "C:\Users\Aishwarya\OneDrive\Desktop\Rural_Infrastructure_Analysis"
   ```
2. Launch Jupyter Notebook:
   ```powershell
   python -m notebook
   ```
3. In your web browser, click on the **`02_Jupyter_Notebooks`** folder.
4. Open and run each notebook **in exact order from `01` to `08`** (in each notebook, click **Run -> Run All Cells**):
   1. `01_Problem_Definition_and_Data_Collection.ipynb`
   2. `02_Data_Preparation.ipynb`
   3. `03_Statistical_Analysis.ipynb`
   4. `04_Exploratory_Data_Analysis.ipynb`
   5. `05_Feature_Engineering_and_Selection.ipynb`
   6. `06_Machine_Learning.ipynb`
   7. `07_Model_Evaluation.ipynb`
   8. `08_Interpretation_and_Conclusion.ipynb`

> **Tip:** Every notebook automatically detects whether it is launched from the project root or from `02_Jupyter_Notebooks/`, so all relative file paths work out of the box.

### Running the Standalone Python Scripts (Optional)
You can also regenerate the cleaned CSV, charts, and model results directly from the project root:
```powershell
python 03_Source_Code/data_preprocessing.py
python 03_Source_Code/visualization.py
python 03_Source_Code/model_training.py
```

---

## 6. Key Verified Results Summary (Reference Year: 2009)
- **Villages:** 450 total (449 inhabited, 1 uninhabited), Population: 556,634 (72.67% Scheduled Tribes).
- **Basic vs. Service Coverage:** Govt Primary School (91.98%) and Hand Pump (97.10%) were widespread, whereas Domestic Power Supply (22.94%), Primary Health Sub-Centres (29.18%), Govt Secondary Schools (11.14%), Public Bus Service (9.80%), Commercial Banks (5.12%), and Treated Tap Water (2.45%) showed large gaps.
- **Machine Learning (`Has_PH_Sub_Centre` prediction, 80/20 stratified split):** Logistic Regression achieved **84.44% Test Accuracy**, **0.6818 F1-Score**, and **0.8450 Test ROC-AUC**, outperforming the Dummy Majority Baseline (71.11% Accuracy, 0.0000 F1, 0.5000 ROC-AUC).
- **K-Means Clustering (`k = 3`):** Grouped villages into Higher Access (204), Moderate Access (232), and Low Access (13) infrastructure tiers.
