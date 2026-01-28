# Hermes Optimus: TI-84 Neural Network Word Classifier (V2.0)

## Project Overview

**Hermes Optimus V2.0** is an advanced word classification system for TI-84 Plus series graphing calculators, featuring a breakthrough hybrid encoding approach. It uses a sophisticated 30-input, 50-hidden neuron, 12-output neuron neural network that achieves 96.24% accuracy on comprehensive testing. The network is trained on a PC with an optimized training pipeline and then deployed to the calculator as standard TI matrix and list files, enabling robust classification of 4-letter words into one of twelve predefined categories with exceptional tolerance for misspellings and input variations.

**Core Components:**

1.  **TI-BASIC Program (`HERMES15.8xp`):**
    * Performs word classification using the pre-loaded 30-50-12 neural network model.
    * Features a menu for classifying words and accessing information.
    * **Crucially, relies on the neural network model (matrices `[I]`, `[J]`, and lists `L₄`, `L₅`) being present in the calculator's RAM.** These files are created from CSVs using tools like SourceCoder/TokenIDE and then transferred by the user.

2.  **Python Scripts (for PC-based operations):**
    * **`train.py` (Trainer):** Trains the 30-50-12 neural network model with hybrid encoding, learning rate decay, and comprehensive data augmentation. Outputs verbose TI-BASIC style weight assignments (for the CSV converter) and can save/load weights in NumPy's `.npz` format.
    * **`weights_to_csv.py` (CSV Exporter):** Converts the verbose weight file from the trainer into separate `.csv` files for matrices `[I]`, `[J]`, and lists `L₄`, `L₅`.
    * **`visualize_network_compact.py` (Visualizer):** Generates six professional visualizations: encoding comparison, encoding heatmaps, network architecture diagram, prediction comparison with confidence scores, weight distributions, and weight matrix heatmaps.

**Target Word Categories (12 words):**
`BACK`, `DARK`, `EACH`, `FROM`, `JUST`, `BEEN`, `GOOD`, `MUCH`, `SOME`, `TIME`, `LIKE`, `ONLY`

## Architecture & Encoding Innovation

### Hybrid Encoding Approach

V2.0 introduces a **hybrid encoding scheme** that combines two complementary encoding strategies:

* **Sorted Positional Values (Dimensions 0-3):** The four letters are sorted alphabetically, and their positions in the alphabet are normalized and stored. This preserves semantic similarity—words with similar letter sets (like `KVTU` and `JUST`) map to similar sorted positions, enabling the network to recognize adjacency relationships.

* **Binary Presence Flags (Dimensions 4-29):** A binary vector indicates the presence/absence of each letter A-Z, capturing the exact composition of the word while remaining order-invariant (true anagram invariance).

This combination allows the network to:
- Recognize scrambled words perfectly (100% accuracy on anagram tests)
- Understand letter adjacency and phonetic similarity (99% accuracy on adjacency-substituted words)
- Achieve robust performance across multiple perturbation types (96.24% overall accuracy on 186 comprehensive test cases)

## Core Functionality and Input Robustness

When trained using `train.py` with its comprehensive data augmentation pipeline, Hermes Optimus V2.0 exhibits exceptional robustness:

* **Perfect Anagram/Scrambled Letter Recognition:** 100% accuracy on completely scrambled word inputs.
* **Adjacency Understanding:** 99% accuracy when letters are replaced with alphabetically adjacent substitutes (e.g., `KVTU` correctly classified as `JUST`).
* **High Tolerance to Typos:** Correctly classifies words despite multiple incorrect letters through multi-letter augmentation training.
* **General Input Noise Immunity:** Resilient to dropped letters, random substitutions, and various deviations from exact spellings.

**Test Coverage:** The model is validated against 186 test cases across 5 categories:
- Original words (12 test words)
- Completely scrambled words (12)
- Single-letter adjacent substitutions (12)
- Multi-letter adjacent substitutions up to 4 letters (48)
- Random letter drops and substitutions (102)

## Features

### TI-84 Program ("HERMES OPTIMUS V2.0")

* **Word Classification:** Classifies user-inputted 4-letter words into one of the 12 categories, displaying the top two predicted words and their confidence scores.
* **Direct Model Usage:** The program directly accesses matrices `[I]`, `[J]` and lists `L₄`, `L₅` from the calculator's RAM.
* **User Interface:** Menu-driven with optional loading bar for classification progress.
* **Neural Network Implementation:**
    * Architecture: 30-input, 50-hidden, 12-output feedforward neural network.
    * Encoding: Hybrid approach combining sorted positional and binary presence flags.
    * Activation Function: Sigmoid, with output clamping for stability.
    * Learning Rate Decay: Exponential decay from initial rate (0.02) to fine-tuning during training.

### Python Scripts

1.  **`train.py` (Trainer):**
    * Trains the 30-50-12 neural network with hybrid encoding.
    * Configurable learning rate, learning rate decay factor, and epochs.
    * Outputs verbose TI-BASIC style weight assignments (e.g., `nn_weights_30_50_12_verbose.txt`) which serve as input for `weights_to_csv.py`.
    * Can save/load weights in NumPy's `.npz` format for Python-side persistence.
    * Implements comprehensive data augmentation: multi-letter adjacent substitution, dropped letters, and random noise.
    * Includes comprehensive testing phase with 5 test modes (original, scrambled, adjacent, drop, multi-letter).
    * Command example: `python3 train.py --epochs 500000 --lr 0.02 --lr-decay 0.3 --hidden-size 50 --test`

2.  **`weights_to_csv.py` (CSV Exporter):**
    * Reads the verbose TI-BASIC weight file from the trainer.
    * Outputs four `.csv` files: `prefix_weights_I.csv`, `prefix_weights_J.csv`, `prefix_bias_L4.csv`, `prefix_bias_L5.csv`.

3.  **`visualize_network_compact.py` (Visualizer):**
    * Generates six professional visualizations of the trained network:
        1. **Encoding Comparison:** 2×3 grid showing how words and their variations are encoded
        2. **Encoding Heatmaps:** Color-coded visualizations of encoding vectors
        3. **Network Architecture:** Professional diagram of the 30-50-12 architecture
        4. **Prediction Comparison:** Bar charts showing prediction confidence across all 12 categories
        5. **Weight Distribution:** Histograms of weight statistics
        6. **Weight Heatmaps:** Visualizations of the `[I]` and `[J]` weight matrices
    * Command example: `python3 visualize_network_compact.py nn_weights_30_50_12.npz --words BACK DARK`

## Rationale for PC-Based Training & Direct Matrix/List File Loading

* **Computational Power:** Effective neural network training is best performed on a PC.
* **Advanced Encoding:** The hybrid encoding scheme requires sophisticated preprocessing that's impractical to implement on-calculator.
* **Data Management:** Weights are trained on PC, converted to CSV files, then imported as standard TI Matrix and List files using SourceCoder.
* **Memory Efficiency:**
    * The main program file (`HERMES15.8xp`) remains compact without embedded weight data.
    * The calculator's RAM stores the matrices `[I]`, `[J]` and lists `L₄`, `L₅` (approx. 22.6KB for a 30-50-12 network).
    * With 24KB total calculator RAM, approximately 1.5KB remains available for program execution and temporary variables.

## System Requirements

### TI-84 Program:

* **Calculator:** TI-84 Plus Silver Edition or compatible TI-84 Plus series model.
* **Transfer Software:** TI Connect™ CE software.
* **Calculator Memory:** Minimum free RAM of ~23KB to hold the program, matrices `[I]` (~1.2KB), `[J]` (~2.4KB), lists `L₄` (~0.2KB), `L₅` (~0.15KB), and operational variables. Total data ~22.6KB with 1.5KB overhead remaining.

### Python Scripts:

* **Python Version:** Python 3.x.
* **Libraries:** NumPy, Matplotlib (`pip install numpy matplotlib`).

## Setup and Installation

### TI-84 Program ("Hermes Optimus V2.0"):

1.  **Obtain Program:** Get the `HERMES15.8xp` file (V2.0 with hybrid encoding support).
2.  **Prepare Matrix/List Files:** Follow **Steps 1-3** in the "Usage Instructions & Workflow" section below to generate `[I].8xm`, `[J].8xm`, `L4.8xl`, and `L5.8xl` files or download the pretrained versions provided with Hermes Optimus V2.0.
3.  **Transfer ALL Files:** Using TI Connect™ CE:
    * Click the "Calculator Explorer" icon (looks like two pages on the left toolbar).
    * Navigate to a desired location on your calculator in the right-hand pane (RAM or Archive).
    * Drag and drop `HERMES15.8xp`, `[I].8xm`, `[J].8xm`, `L4.8xl`, and `L5.8xl` from your computer into the TI Connect CE window for your calculator. Ensure all files are sent.

### Python Scripts:

1.  **Download:** Obtain `train.py`, `weights_to_csv.py`, and `visualize_network_compact.py`.
2.  **Install Python 3 & Libraries:**
    ```bash
    pip install numpy matplotlib
    ```

## Usage Instructions & Workflow

This workflow details training the V2.0 model with hybrid encoding, preparing data via CSVs and SourceCoder/TokenIDE, and deploying to the calculator.

**Step 1: Train the Neural Network Model (PC)**

* Use `train.py` with optimized parameters for V2.0.
* **Command Example:**
    ```bash
    python3 train.py --epochs 500000 --lr 0.02 --lr-decay 0.3 --hidden-size 50 --test
    ```
* **Key Output:**
    * `nn_weights_30_50_12_verbose.txt` (verbose TI-BASIC format)
    * `nn_weights_30_50_12.npz` (NumPy format for visualization and re-testing)
* **Expected Performance:** ~96.24% accuracy across all 186 test cases.

**Step 2: Convert Verbose Weights to CSV Files (PC)**

* Use `weights_to_csv.py`.
* **Command Example:**
    ```bash
    python3 weights_to_csv.py nn_weights_30_50_12_verbose.txt --input_neurons 30 --hidden_neurons 50 --output_neurons 12
    ```
* **Output:** This will create:
    * `weights_I.csv` (50 rows × 30 columns)
    * `weights_J.csv` (12 rows × 50 columns)
    * `bias_L4.csv` (50 elements for hidden layer bias)
    * `bias_L5.csv` (12 elements for output layer bias)

**Step 3: Convert CSV Files to TI Calculator Files (PC - Using SourceCoder)**

1.  **Open SourceCoder:** This tool can import CSV data into TI data types.
    * **SourceCoder (Web):** Go to [Cemetech's SourceCoder](https://www.cemetech.net/sc/).
2.  **Import CSV and Export as TI Files:**
    * **For Matrix `[I]`:**
        * In SourceCoder/TokenIDE, find the option to create/import a matrix.
        * Import `weights_I.csv`.
        * Ensure dimensions are set correctly (50 rows, 30 columns for `[I]`).
        * Save/Export this matrix as `[I].8xm`.
    * **For Matrix `[J]`:**
        * Import `weights_J.csv`.
        * Ensure dimensions are set correctly (12 rows, 50 columns for `[J]`).
        * Save/Export this matrix as `[J].8xm`.
    * **For List `L₄`:**
        * Import `bias_L4.csv`.
        * Ensure it's a list with 50 elements.
        * Save/Export this list as `L4.8xl`. (The name on the calculator should be `L₄`).
    * **For List `L₅`:**
        * Import `bias_L5.csv`.
        * Ensure it's a list with 12 elements.
        * Save/Export this list as `L5.8xl`. (The name on the calculator should be `L₅`).
    * **Naming:** When saving/exporting from SourceCoder, ensure the filenames are exactly `[I].8xm`, `[J].8xm`, `L4.8xl`, and `L5.8xl` so the TI-BASIC program can find them by their default system names (`[I]`, `[J]`, `L₄`, `L₅`) once on the calculator.

**Step 4: Transfer Program and Data Files to Calculator**

1.  **Connect Calculator:** Connect your TI-84 to your PC.
2.  **Open TI Connect™ CE.**
3.  **Send Files:**
    * Click the "Calculator Explorer" icon (often on the left toolbar, may look like two pages).
    * Drag and drop the following files from your computer into the TI Connect CE window for your calculator (preferably into RAM):
        * `HERMES15.8xp` (your main program file, V2.0)
        * `[I].8xm`
        * `[J].8xm`
        * `L4.8xl`
        * `L5.8xl`
    * Ensure all 5 files are successfully transferred.

**Step 5: Use Hermes Optimus on the Calculator**

1.  **Run Program:** On your TI-84, press `[prgm]`, select `HERMES15`, and press `[enter]`.
2.  **Main Menu:** Select `CONTINUE`.
3.  **Classifier Menu:**
    * `CLASSIFY`: Select this to input a 4-letter word. The program will use the matrices and lists directly from RAM with hybrid encoding applied on-calculator.
    * `ABOUT`: Displays program information.
    * `EXIT`: Exits the program.

**Step 6 (Optional): Visualize Weights and Test Results on PC**

* Use `visualize_network_compact.py` to generate six professional visualizations.
* **Command Example:**
    ```bash
    python3 visualize_network_compact.py nn_weights_30_50_12.npz --words BACK DARK JUST
    ```
* **Output:** Generates 6 PNG files showing encoding comparison, architecture, predictions, weights, and distributions.

## Technical Specifications

* **Neural Network Architecture:** 30-50-12 (30 input neurons, 50 hidden layer neurons, 12 output neurons).
* **Input Encoding:** Hybrid approach combining:
    * Sorted positional values (4 dimensions)
    * Binary presence flags for A-Z (26 dimensions)
* **Word Categories:** 12 predefined 4-letter words.
* **Model Data Storage on Calculator:** Standard TI Matrix files (`[I].8xm`, `[J].8xm`) and TI List files (`L4.8xl`, `L5.8xl`) stored in RAM.
* **Activation Function:** Sigmoid.
* **Training:** Learning rate 0.02 with exponential decay (factor 0.3) over 500,000 epochs.
* **Test Accuracy:** 96.24% across 186 comprehensive test cases.

## Troubleshooting & Notes

* **`ERR:MEMORY` on Calculator:**
    * If it occurs when **launching the program**: Ensure your calculator has sufficient initial free RAM (~23KB). V2.0 requires more memory than V1.0 due to the expanded encoding.
    * If it occurs during **CLASSIFY**: The matrices or lists may be too large or corrupted. Re-verify matrix dimensions in SourceCoder.

* **`ERR:UNDEFINED` when running `CLASSIFY`:** This means one or more of `[I]`, `[J]`, `L₄`, or `L₅` were not successfully transferred to the calculator or were deleted. Re-transfer the `.8xm` and `.8xl` files.

* **`ERR:INVALID DIM` during `CLASSIFY`:** This indicates a mismatch between the dimensions expected by the TI-BASIC program (30-50-12) and the actual dimensions of the matrix/list files transferred. Verify:
    * `[I]` is 50 rows × 30 columns
    * `[J]` is 12 rows × 50 columns
    * `L₄` has 50 elements
    * `L₅` has 12 elements

* **Predictions seem inaccurate:** Ensure you trained the model with the V2.0 `train.py` script using the recommended parameters (`--lr 0.02 --lr-decay 0.3`). The hybrid encoding is critical to performance.

* **Python Script Errors:** Ensure all Python dependencies are installed with `pip install numpy matplotlib`.

* **File Paths:** Use correct relative or absolute paths when running Python scripts.

## Version History

* **V2.0** (Current): Hybrid encoding approach achieving 96.24% accuracy on comprehensive testing. Expanded from 4-input to 30-input architecture. Added learning rate decay and multi-letter augmentation. Enhanced visualization suite.
* **V1.0** (Legacy): Original 4-60-12 architecture with positional character encoding.

## What's New in V2.0

1. **Hybrid Encoding:** Breakthrough combination of sorted positional values and binary presence flags.
2. **Superior Accuracy:** 96.24% on comprehensive testing vs. 84% plateau in V1.0.
3. **Adjacency Understanding:** 99% accuracy on letter-substituted variations.
4. **Learning Rate Decay:** Improved training convergence with exponential decay.
5. **Comprehensive Visualization:** Six professional visualizations replacing single script.
6. **Memory Optimization:** Reduced hidden neurons from 60 to 50 while improving accuracy through better encoding.
7. **Enhanced Testing:** 186 test cases across 5 categories vs. ~40 in V1.0.

This revised workflow leverages the hybrid encoding innovation for significantly improved robustness and accuracy while maintaining compatibility with standard TI file formats and the TI-84 Plus hardware constraints.
