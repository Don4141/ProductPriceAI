# ProductPriceAI

ProductPriceAI is an end-to-end AI and machine learning framework for predicting product prices from unstructured textual descriptions. The project integrates traditional machine learning, deep learning, parameter-efficient LLM fine-tuning, Retrieval-Augmented Generation (RAG), and multi-agent ensemble modeling into an interactive price prediction application.

## Project Highlights

- Processed over **8.2 million Amazon product records** across eight product categories, curating approximately 820,000 samples for model development and evaluation.
- Implemented scalable LLM-based data preprocessing using GPT-OSS-20B and Groq's asynchronous Batch API.
- Developed and evaluated statistical baselines, traditional machine learning models, neural networks, and LLM-based prediction approaches.
- Fine-tuned **Llama 3.2-3B using QLoRA**, monitored training performance with Weights & Biases, and deployed the model on Modal for remote GPU-based inference.
- Built a persistent ChromaDB vector database containing approximately **800,000 product embeddings** for semantic retrieval and RAG-based price prediction using GPT-5.1.
- Developed a modular multi-agent ensemble framework and an interactive Gradio application for end-to-end product price prediction.

## Model Performance and Comparative Evaluation

<p align="center">
  <img src="data/plots/ProductPriceAI_MAE.png"
       alt="Comparative mean absolute error across ProductPriceAI prediction models"
       width="850">
</p>

<p align="center">
  <em><strong>Figure 1.</strong> Comparative performance of product price prediction models based on mean absolute error (MAE). Lower values indicate better predictive performance.</em>
</p>

The multi-agent ensemble achieved the lowest MAE of **$32.06**, 
followed by GPT-5.1 with RAG ($33.21) and the QLoRA fine-tuned 
Llama 3.2-3B ($47.39). The ensemble reduced MAE by **71.4%** 
relative to the constant-price baseline, 47.9% relative to 
XGBoost, and 3.5% relative to GPT-5.1 with RAG. These results 
demonstrate the predictive potential of integrating fine-tuned 
LLMs, semantic retrieval, and neural network models within 
an ensemble framework.

## Interactive Application Demo

<p align="center">
  <img src="data/plots/ProductPriceAI_Gradio_UI.png"
       alt="ProductPriceAI multi-agent price prediction interface"
       width="950">
</p>

<p align="center">
  <em><strong>Figure 2.</strong> Gradio-based interface demonstrating
  multi-agent price prediction, execution logs, estimated-versus-listed
  price comparison, and prediction history.</em>
</p>

ProductPriceAI provides an interactive Gradio interface that integrates a fine-tuned Llama 3.2-3B model, GPT-5.1 with RAG, 
and a trained artificial neural network into a unified multi-agent price prediction framework. The application supports 
real-time agent execution logs, estimated-versus-listed price comparisons and session-based prediction history.

## Technical Stack

| Domain | Technologies |
|---|---|
| Programming and Data Processing | Python, NumPy, Pandas |
| Machine Learning and Deep Learning | Scikit-learn, XGBoost, PyTorch |
| LLM Engineering | Transformers, PEFT, TRL, QLoRA, BitsAndBytes |
| LLM Integration | Groq API, OpenAI API, LiteLLM |
| Semantic Search and RAG | Sentence Transformers, ChromaDB |
| Experiment Tracking | Weights & Biases (W&B) |
| Data Visualization | Matplotlib, Plotly, t-SNE |
| Deployment and Application Development | Modal, Gradio |
| Model and Dataset Management | Hugging Face Hub, Joblib |
| Development and Version Control | Google Colab, Git, GitHub |

## Project Overview

### 1. Data Curation and Exploratory Data Analysis

Developed a scalable data curation pipeline using over 8.2 million product records from the Amazon Reviews 2023 dataset. Conducted exploratory data analysis to assess data completeness, price distributions, text lengths, and redundancy across product metadata.

Established data-driven filtering criteria, retaining products priced between $0.50 and $1,000 with sufficient descriptive information. Created full and lightweight datasets with separate training, validation, and test splits to support large-scale model development and rapid experimentation.

### 2. LLM-Based Data Preprocessing

Implemented an automated preprocessing pipeline using GPT-OSS-20B, LiteLLM, and Groq's Batch API to transform unstructured product metadata into concise, standardized summaries containing product titles, categories, brands, descriptions, and relevant specifications.

Developed reusable batch-processing components for asynchronous job submission, status tracking, result retrieval, and output reconstruction. Implemented batch recovery and persistent state management to resume interrupted preprocessing workflows without resubmitting completed jobs.

### 3. Traditional Machine Learning and Baseline Modeling

Established random and constant-price prediction baselines and developed numerical and NLP-based Linear Regression, Random Forest, and XGBoost models.

Implemented feature engineering using product weight, missing-value indicators, text length, and sparse bag-of-words representations generated through CountVectorizer and HashingVectorizer. Evaluated these approaches to establish reference performance for more advanced prediction models.

### 4. Deep Learning and Representation Learning

Developed PyTorch-based Artificial Neural Network (ANN) and Stacked Autoencoder (SAE) regression models to learn nonlinear relationships between product descriptions and prices.

Implemented unsupervised autoencoder pretraining to compress 5,000-dimensional text representations into 64-dimensional latent features. Integrated the pretrained encoder with a regression head and performed supervised fine-tuning using differential learning rates and validation-based model selection.

### 5. LLM Fine-Tuning and Experiment Tracking

Fine-tuned Meta's Llama 3.2-3B using Supervised Fine-Tuning (SFT) and Quantized Low-Rank Adaptation (QLoRA) to generate numerical price estimates from product descriptions.

Analyzed token-length distributions across approximately 820,000 product summaries and established a 110-token summary cutoff that preserved 93.4% of summaries without truncation. Generated structured prompt-completion pairs for supervised fine-tuning.

Applied 4-bit NF4 quantization, double quantization, gradient checkpointing, mixed-precision training, and LoRA adapters targeting attention and feed-forward projection layers to optimize GPU memory utilization and training efficiency.

Integrated [Weights & Biases (W&B)](https://wandb.ai/) for experiment tracking and monitoring training and validation loss, learning rate schedules, and model convergence. Evaluated fine-tuning performance across training checkpoints and selected the step-6,800 adapter for downstream inference.

### 6. Cloud Deployment and Remote Inference

Deployed the fine-tuned Llama 3.2-3B model on Modal as a remotely accessible GPU-powered inference service. Implemented a reusable prediction interface that accepts product descriptions and returns numerical price estimates.

Integrated the deployed model into the multi-agent framework, separating model hosting and inference from application-level prediction logic.

### 7. Semantic Search and Retrieval-Augmented Generation

Generated 384-dimensional semantic embeddings for approximately 800,000 training product summaries using the all-MiniLM-L6-v2 Sentence Transformer. Indexed the embeddings, product descriptions, categories, and prices in a persistent ChromaDB vector database.

Implemented semantic similarity search to retrieve the five nearest products for an unseen product description. Integrated GPT-5.1 as the generative component of the RAG pipeline, leveraging retrieved product descriptions and known prices to generate context-informed price estimates without additional fine-tuning.

Applied two- and three-dimensional t-SNE to explore semantic relationships and category-level clustering within the product embedding space.

### 8. Multi-Agent Ensemble Framework

Developed a modular multi-agent architecture integrating complementary prediction approaches:

| Component | Function |
|---|---|
| Preprocessor | Standardizes input product descriptions using GPT-OSS-20B. |
| Specialist Agent | Generates predictions using the fine-tuned Llama 3.2-3B model deployed on Modal. |
| Frontier Agent | Generates context-informed predictions using GPT-5.1 and RAG. |
| Neural Network Agent | Performs inference using a trained PyTorch ANN and its associated text vectorizer. |
| Ensemble Agent | Coordinates preprocessing and model inference, combining individual predictions into a final price estimate. |

The framework separates preprocessing, model inference, semantic retrieval, and prediction aggregation into reusable components, supporting maintainability and future model integration.

### 9. Model Evaluation and Comparative Analysis

Implemented a reusable, concurrent model evaluation framework to compare statistical baselines, traditional machine learning, deep learning, fine-tuned LLM, RAG-based, and ensemble prediction approaches using held-out test data.

Evaluated predictive performance using mean absolute error (MAE), mean squared error (MSE), coefficient of determination (R²), and estimated 95% confidence intervals for MAE. Generated prediction-versus-actual scatterplots, error distributions, and running MAE visualizations to assess predictive accuracy, error variability, and generalization performance.

### 10. Interactive Application Development

Developed an interactive Gradio application that integrates the multi-agent ensemble framework into a unified product price prediction interface.

The application supports natural language product descriptions, automated preprocessing, model inference, prediction aggregation, real-time agent execution logs, price comparison, session-based prediction history, and interactive three-dimensional visualization of semantic product embeddings using Plotly.

Implemented persistent vector database archiving and restoration to support application initialization across Google Colab sessions without regenerating product embeddings.

### 11. Model Management and Reproducibility

Published curated datasets, prompt-completion datasets, fine-tuned LLM adapters, trained model artifacts, and associated text vectorizers to Hugging Face Hub.

Developed reusable Python modules for data curation, batch processing, preprocessing, model evaluation, inference, agent orchestration, and application development. Maintained reproducible experimental workflows, dependency management, and version control using Google Colab, Git, and GitHub.

## System Architecture

The prediction application integrates three complementary modeling approaches through a shared preprocessing and ensemble framework.

```mermaid
flowchart TD
    A[Product Description] --> B[LLM Preprocessor]
    B --> C[Specialist Agent]
    B --> D[Frontier Agent]
    B --> E[Neural Network Agent]

    C --> F[Llama 3.2-3B on Modal]
    D --> G[Semantic Search]
    G <--> H[ChromaDB Vector Database]
    G --> I[GPT-5.1]
    E --> J[Trained PyTorch ANN]

    F --> K[Ensemble Prediction]
    I --> K
    J --> K

    K --> L[Gradio Application]
```

## Project Notebooks

| Notebook | Description |
|---|---|
| `Data_Curation_and_EDA.ipynb` | Large-scale data exploration, filtering, curation, and dataset partitioning. |
| `Data_Preprocessing.ipynb` | LLM-based summarization, asynchronous batch processing, and recovery workflows. |
| `Evaluation_Baselines_Traditional_ML.ipynb` | Baseline modeling, regression, deep learning, and performance evaluation. |
| `Traditional_ML_Modeling_and_Evaluation.ipynb` | Traditional machine learning, neural network development, representation learning, and model evaluation. |
| `Llama_3.2_3B_QLoRA_FineTuning.ipynb` | Token analysis, prompt engineering, QLoRA fine-tuning, experiment tracking, and inference. |
| `RAG_and_Multi_Agent_Ensemble_Price_Prediction.ipynb` | Semantic embeddings, vector database development, RAG, cloud deployment, and agent orchestration. |
| `Gradio_UI.ipynb` | Interactive application development, vector database restoration, and application launch. |

## Key Technical Competencies

Large-scale data processing, NLP, feature engineering, supervised and unsupervised learning, representation learning, parameter-efficient LLM fine-tuning, GPU memory optimization, experiment tracking, semantic search, vector databases, RAG, agentic AI, ensemble modeling, cloud deployment, interactive application development, and reproducible AI/ML engineering.
