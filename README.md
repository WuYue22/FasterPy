<div align="center">
  <h1 align="center"><span style="font-family: Consolas;">FasterPy</span>: An LLM-based Code Execution Efficiency Optimization Framework</h1>
</div>


<div align="center">
    <a href="https://github.com/WuYue22/FasterPy">
      <img src="https://img.shields.io/badge/Code-GitHub-2d333b?style=flat-square&logo=github" alt="github">
    </a>
    <a href="https://arxiv.org/abs/2512.22827">
      <img src="https://img.shields.io/badge/Paper-arXiv-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv">
    </a>
    <hr>
</div>

# <span style="font-family: Consolas;">FasterPy</span>
**<span style="font-family: Consolas;">FasterPy</span>** is a framework designed to optimize the code execution efficiency of LLMs-generated python code.
By combining retrieval-augmented generation (RAG) with low-rank fine-tuning, 
the framework adaptively enhances large language models (LLMs) for code efficiency optimization tasks.

![overview](doc/FasterPy.png)
## ✨ Features
- **Retrieval-Augmented Generation**: We built a knowledge base containing over 6w entries to retrieve code optimization suggestions.
- **Low-Rank Adaptation (LoRA)**: We performed low-rank fine-tuning of the LLMs using the slow codes and the retrieved optimization suggestions.

[//]: # ()

------
## 🚀 Quick Start

### Environment Setup
Follow these steps to set up the environment for <span style="font-family: Consolas;">FasterPy</span>:
```shell
conda create -n fsp python=3.11
conda activate fsp
pip install -r requirements.txt
```
### Data Preparation
**1. Knowledge Base**

We provide the dataset **[OD-base](https://huggingface.co/datasets/YueWu2/code-opt-knowledge/tree/main)**, which serves as the knowledge base used by RAG for code execution efficiency optimization. OD-base is derived from two existing public datasets, namely [the Python split of PIE](https://drive.google.com/file/d/1ec8eOWgnBrzy2HlNDlTX6iURwQcIxDXH/view?usp=sharing) and [Mercury](https://huggingface.co/datasets/Elfsong/Mercury).
Details of the data processing can be found in Section 5.2 of our paper .

Each line in OD-base.jsonl contains a JSON object with the following fields:
```json
{
  "input": "(string)the column name for the slow code",
  "target": "(string)the column name for the faster code",
  "diff": "(string)the differences between input and target, representing in the unified diff style.",
  "rate": "(float)execution efficiency improvement rate",
  "summary": "(string)natural language summary of code execution efficiency optimization related to the slow_code",
  "vector": "(string)768-dimensional vector representation obtained from embedding the input"
}
```
After downloading, please place it in the `dataset/knowledge-base` directory.

You can also build it yourself.
Run `py dataset/package.py` to convert a dataset containing the `diff` field into a format suitable for batch summary generation,
and then run `py dataset/generate_summary.py` to batch-generate code optimization summaries (`summary`).
Run `py dataset/vector_generate.py` to batch embed the code in the `input` field into vectors and save them to the `vector` field.

**2. Train dataset**

We provide the training dataset **train\_data\_msg.jsonl** in `dataset/train-data` for low-rank fine-tuning of LLMs.
You can also build it yourself, but please ensure it is in **message** format.
We provide the script `convert_to_message.py` to convert a dataset containing the `input`, `target`, and `suggestions` fields into **message** format.

**3. Evaluation Dataset**

We adopt the test dataset from [the Python split of the PIE](https://drive.google.com/file/d/1ec8eOWgnBrzy2HlNDlTX6iURwQcIxDXH/view?usp=sharing) and the eval dataset from [Mercury](https://huggingface.co/datasets/Elfsong/Mercury) as the basis for model evaluation.

Notably, we removed any samples exhibiting missing or incompatible packages, runtime errors, or mismatches between the program output and
the expected results defined by the test cases.
After filtering, the evaluation dataset consists of **989 test instances** that can stably run and produce correct outputs under the current environment.

The evaluation dataset is provided in this repository at `eval/to_be_eval/test-with-sug.jsonl`.
It contains fields: `slow_code_col`, `model_generated_potentially_faster_code_col` (an empty field intended to store the model-generated result) and `solutions`.

### Model Fine-tuning
Use the following command to download the model into the `models` directory:
```shell
huggingface-cli download --resume-download Qwen/Qwen2.5-7B-Instruct --local-dir /models
```
Then run the following command to fine-tune the model:
```shell
py train/train.py
```

### Start <span style="font-family: Consolas;">FasterPy</span>
On the first run, execute the following command to import the knowledge base into the vector database:
```shell
py knowledge-base/import_data.py
```
Run the following command to start <span style="font-family: Consolas;">FasterPy</span>:
```shell
py pipeline/main.py [-modelpath ./my_model]
```

For easier evaluation, we provide the script `generate.py` for batch generation of optimized code.
Prepare a jsonl file in the following format:
```json
{
  "slow_code_col":"the column name for the input code to be optimized",
  "model_generated_potentially_faster_code_col":"slow_code_col after applying awesome_optimization. This is the code that will be evaluated.",
  "suggestion":"[{'text': 'suggestion in natural language', 'rate': (float)optimization rate, 'distance': (float)distance}, {'text': 'suggestion2', 'rate': (float), 'distance': (float)}]"
}
```

Then run the following command to perform batch generation:
```
py train/generate.py
```
The generated optimized code will be filled into the `model_generated_potentially_faster_code_col` field.

------
## 📊 Evaluation
We use the [Mercury evaluation program](https://github.com/Elfsong/Mercury_Eval) to evaluate code efficiency




### Benchmarks

To evaluate the performance of <span style="font-family: Consolas;">FasterPy</span>, we benchmarked it across several representative large language models (LLMs) of different parameter scales:

- **DeepSeek-Coder-6.7B-Instruct**: a medium-scale coding-specific model fine-tuned for code generation and reasoning tasks.

- **Qwen2.5-Coder-7B-Instruct**: a coding-specialized version of the Qwen2.5 series, optimized for program understanding and generation.

- **CodeLlama-7B-Instruct**: an open-source, instruction-tuned model from Meta designed for multilingual code generation and completion.

- **Qwen-Max-0125**: a large-scale mixture-of-experts (MoE) model representing high-end commercial performance.

- **Codex (GPT-5-Codex)**: a large-scale coding-specific LLM, demonstrating strong capabilities in code understanding and generation across multiple programming languages.

These models collectively provide a balanced benchmark covering both open-source and proprietary, medium and large-scale LLMs, enabling a robust evaluation of <span style="font-family: Consolas;">FasterPy</span>’s optimization effectiveness.

------
## 📋 Repository Structure
Here we explain each part of this repo.

```plaintext
├── data-collection             # Tools for cleaning, merging and generating dataset; currently unfinished, and we will continue development in the future
├── dataset                     # Dataset for training and scripts for preprocessing dataset
├── doc                         # Assets for the README
├── eval                        # Scripts for evaluating this framework and evaluation results
│ ├── eval-results              # Evaluation results of this framework 
│ ├── to_be_eval                # Generated optimized code results to be evaluated
│ ├── sample_eval_config.yaml   # Sample evaluation config
│ └── others                    # Other evaluation scripts, currently unfinished
├── knowledge                   # Code related to Retrieval-Augmented Generation (RAG)
├── pipeline                    # The framework itself
├── train                       # Code for training the model and generate use this model
├── README.md                   # Description of this replication package
├── config.json                 # Project configuration file (paths, hyperparameters, settings)
└── requirements.txt            # Python package dependencies
```

## 📝 Citation

```bibtex
@article{Wu2026FasterPy,
  author = {Wu, Yue and Han, Minghao and Li, Ruiyin and Liang, Peng and Tahir, Amjed and Li, Zengyang and Feng, Qiong and Shahin, Mojtaba},
  title = {{FasterPy: An LLM-based Code Execution Efficiency Optimization Framework}},
  journal={arXiv preprint arXiv:2512.22827},
  year={2026}
}
```
