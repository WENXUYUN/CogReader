# **Brain-Inspired fMRI-to-Text Decoding via Incremental and Wrap-Up Language Modeling**.

Code of the paper **Brain-Inspired fMRI-to-Text Decoding via Incremental and Wrap-Up Language Modeling**.

## Abstract

Decoding natural language text from non-invasive brain signals, such as functional magnetic resonance imaging (fMRI), remains a central challenge in brain-computer interface research. While recent advances in large language models (LLMs) have enabled open-vocabulary fMRI-to-text decoding, existing frameworks typically process the entire fMRI sequence in a single step, leading to performance degradation when handling long input sequences due to memory overload and semantic drift. To address this limitation, we propose a brain-inspired sequential fMRI-to-text decoding framework that mimics the human cognitive strategy of segmented and inductive language processing. Specifically, we divide long fMRI time series into consecutive segments aligned with optimal language comprehension length. Each segment is decoded incrementally, followed by a wrap-up mechanism that summarizes the semantic content and incorporates it as prior knowledge into subsequent decoding steps. This sequence-wise approach alleviates memory burden and ensures semantic continuity across segments. In addition, we introduce a text-guided masking strategy integrated with a masked autoencoder (MAE) framework for fMRI representation learning. This method leverages attention distributions over key semantic tokens to selectively mask the corresponding fMRI time points, and employs MAE to guide the model toward focusing on neural activity at semantically salient moments, thereby enhancing the capability of fMRI embeddings to represent textual information. Experimental results on the Narratives dataset demonstrate that our method significantly outperforms state-of-the-art approaches, with performance gains increasing as decoding length grows.

## Method Overview

### ![Method](/Users/luwentao/Desktop/CogReader/img/Method.png)

Overview of our proposed method. (a) Stage A: fMRI representation learning; (b) Stage B fMRI-to-text decoding.

## Experiments

### Preparing

1. Download the [Narratives Dataset](https://datasets.datalad.org/?dir=/labs/hasson/narratives) and HCP S1200.

2. Download the [BERT](https://huggingface.co/google-bert/bert-base-uncased) and BART.

3. Create and activate conda environment named `CogReader` from `environment.yaml`

   ```bash
   conda env create -f environment.yaml
   conda activate CogReader
   ```

### Stage A: fMRI

In StageA, we first pre-trainBrain Encoder and Brain Decoder with a MSE loss to learn fMRI representations from fMRI data from HCP S1200. 

**Preparing**

First of all, you need to modify the relevant data access code in Phase1.py and change the data address in train file to your own storage path.

**Training Model**

You can run

```bash
python Phase1.py
```

to pretrain the model by youself. After the pretraining is complete, the model checkpoint will be saved in the results folder.

**Preparing**

Please modify the relevant data access code in Phase2.py and change the data address in train file to your own storage path.

**Training Model**

Once you have the pre-trained model, you can run

```bash
python Phase2.py
```

to finetune the model on the Narratives dataset.

### Stage B: fMRI-to-text decoding

**Preparing**

We use the Narratives dataset in this Stage. Please change the relevant data path to your path in the Phase3.py.

You can run the following commands to finetune the pretrained BART.

```bash
python Phase3.py
```

### Inference

Run this stage with trained checkpoints:

```bash
python Inference.py
```

he results and generated samples will be saved locally at `./Results`


## Acknowledgements

Some parts of the code of this project are adapted from UniCoRN. Special thanks to their great works.

## Citation

Please cite our paper if the code should be useful for you.
