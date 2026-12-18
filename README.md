# LLM / VLM Fundamental Study

## Purpose

This site exists to study LLMs and the techniques behind VLMs.

<img src="image/README/welcom_llm.png" alt="LLM study" width="700" style="display: block; margin: 0 auto;">

## Start here

New to the repository? These are the best entry points:

1. [Learning order: from NumPy to a fully connected layer](docs/16-order-to-learn.md) — the prerequisite map.
2. [Roadmap of LLM](docs/roadmap_llm.md) — how the topics fit together.
3. [Roadmap of VLM](docs/roadmap_vlm.md) — the vision-language track.
4. [Sparse attention](docs/sparce_attention.md) — local/global attention and long-context efficiency.
5. [All study notes](docs/) — roadmaps, tuning, trends, and architecture notes. The published site is [shinichi0713.github.io/LLM-fundamental-study](https://shinichi0713.github.io/LLM-fundamental-study/).

## Repository map

Every area in the repository, with one entry point. Detailed notes live in the linked directories.

| Area | What you'll find | Entry point |
| --- | --- | --- |
| Foundations | Activations, graph theory, optimization, training stability | [basics_nn/basic_readme.md](basics_nn/basic_readme.md) |
| Sequential models | RNN / LSTM / CNN / Transformer comparison | [sequential_nn/README.md](sequential_nn/README.md) |
| Attention | QKV, multi-head, local/global, Flash Attention, RoPE-BERT | [attention/doc/1-query_mha.md](attention/doc/1-query_mha.md) |
| Tokenizer | SentencePiece training and sentence vectors | [tokenizer/doc/1-tokenizer.md](tokenizer/doc/1-tokenizer.md) |
| Selective computation | MoD, early exit, layer skip, router tuning, LoRA | [selective_layer/readme.md](selective_layer/readme.md) |
| LLM implementation | GPT/LLaMA from scratch, MoE, Mamba, RAG, QLoRA | [llm/readme_llm.md](llm/readme_llm.md) |
| Alignment | RLHF, DPO/IPO/KTO/ORPO, GRPO | [RLHF/README.md](RLHF/README.md) |
| Agents | ReAct, MCP, AgentScope | [agent/doc/2_ai_agent.md](agent/doc/2_ai_agent.md) |
| World models | RSSM/JEPA, predictive models, planning | [world_model/0_world_model.md](world_model/0_world_model.md) |
| Knowledge distillation | Response- and feature-based distillation | [knoeledge_distillation/doc/1-summary.md](knoeledge_distillation/doc/1-summary.md) |
| Vision | ViT, 3D geometry, SAM2, VAE/LDM, ResNet | [vision_ai/](vision_ai/) |
| Multi-modal | Cross-attention, anomaly detection | [multi-modal/document/cross-atten.md](multi-modal/document/cross-atten.md) |
| VLM | Q-Former / MLP adapter integration | [vlm/src](vlm/src) |
| Evaluation & tools | TensorBoard, LLM/VLM evaluation, circuit tracing | [evaluate_method/README.md](evaluate_method/README.md) |
| Books | Math foundations for LLMs (work in progress) | [books/llm-math-lessons/intro.md](books/llm-math-lessons/intro.md) |
| Articles | Standalone technical notes | [articles/](articles/) |
| Datasets | Public datasets and pandas practice | [datasets_public/README.md](datasets_public/README.md) |
| Study notes (docs) | Roadmaps, tuning, trends, architectures | [docs/](docs/) |

## Related Repositories

Code is stored at the URL below:

[Shinichi0713/LLM-fundamental-study: this site is the fundamental page of LLM-mechanism](https://github.com/Shinichi0713/LLM-fundamental-study)

I also have a reinforcement-learning repository:

[Shinichi0713/Reinforce-Learning-Study](https://github.com/Shinichi0713/Reinforce-Learning-Study)

## My Work

The author is currently authoring a comprehensive book on LLMs. It is designed to guide readers through the process of building an LLM from the ground up, enabling them to master the underlying technologies of today's language models. This is a must-read for anyone serious about learning the inner workings of LLMs.

<img src="image/README/1767397068346.png" alt="The Logic of LLMs" width="700" style="display: block; margin: 0 auto;">

[大規模言語モデルが言葉を紡ぐ理屈読本: Pythonで動かして体験して学ぶ](https://www.amazon.co.jp/dp/B0GD96KJWG)

# Notes

The sections below are the long-form study notes. Each area opens with a short summary and links to the detailed experiment or implementation.

## Foundations

The basic building blocks: activations, optimization, training stability, and sequence models.

### Basics of Neural Networks

The essence of the basics of neural networks is described on the page below.

The description covers:

- activation functions
- graph theory
- optimization
- stability methods for training

<img src="image/README/climing_pinokio.png" alt="Neural network basics" width="500" style="display: block; margin: 0 auto;">

The result of this investigation is shown below.

[Basic of understanding LLM](basics_nn/basic_readme.md)

### Time Series Neural Networks

Handling sequential data and word relationships. To process textual data, it is crucial to handle sequential data and to understand the relationships between words within a sentence. This section focuses on the neural networks designed for those challenges.

#### Summary of Challenges in Conventional Models for Text Processing

| Feature | RNN / LSTM | CNN | Transformer (LLM) |
| :--- | :--- | :--- | :--- |
| **Computational Process** | **Sequential (slow, no parallelization)** | Parallelizable | **Ultra-parallel (high speed)** |
| **Information Handling** | Compresses all past information into a single point | Local (within a fixed window only) | **Self-attention (directly calculates relationships between all tokens)** |
| **Long-Term Dependency** | Poor (vanishing gradient) | Poor (requires extremely deep layers) | **Excellent (consistent regardless of distance)** |
| **Positional Information** | Implicitly maintained through sequential processing | Often lost with pooling | **Explicitly defined with positional encoding** |
| **Scalability** | Difficult | Possible, but unsuitable for language tasks | **Extremely easy (scaling laws)** |

[Sequential Neural Network](sequential_nn/README.md)

### LayerNorm

**Layer Normalization (LayerNorm)** helps stabilize neural network training by normalizing each layer's activations per sample (not across the batch).

For an input vector $x$, it normalizes using:

$$
\text{LayerNorm}(x_i) = \gamma \frac{(x_i - \mu)}{\sigma + \epsilon} + \beta
$$

where $\mu$ and $\sigma$ are the mean and standard deviation of $x$, and $\gamma, \beta$ are learnable parameters.

**Why it stabilizes training:**

1. Keeps activations at a consistent scale → prevents exploding/vanishing gradients.
2. Maintains stable feature distributions across layers → smoother convergence.
3. Independent of batch size → works well with RNNs and Transformers.

**In short:** LayerNorm acts like a "temperature regulator" for each layer, ensuring that signals remain well-scaled and learning stays stable and efficient.

LayerNorm is a learnable layer. The visualization below shows how the output distribution changes during training.

![LayerNorm training](image/README/layernorm_training.gif)

## Attention

Self-attention lets each token gather information from other tokens. The notes below move from the Q/K/V intuition to efficient implementations.

### Meaning: Query, Key, and Value

The **Q (Query)**, **K (Key)**, and **V (Value)** in the attention mechanism are often compared to **"searching in a library"** or **"searching for a video on YouTube."** This system is designed to efficiently extract "the most contextually relevant information" from a vast amount of data. Here is a beginner-friendly breakdown of each role.

**1. Analogizing with a search system**

Imagine you are looking for a video on YouTube:

- **Query (Q): "The keywords you just typed into the search bar."**
  - *Example:* "How to cook delicious curry."
  - *Role:* This is exactly what you "want to know" or "are looking for" right now.
- **Key (K): "The titles and tags of the videos."**
  - *Example:* "Ultimate Curry from Spices," "Quick 5-Minute Curry Recipe."
  - *Role:* These are the "labels or indices" used to match against the Query. They are used to measure how well a video matches your Query.
- **Value (V): "The video file itself (the content)."**
  - *Role:* This is the "actual information" you want to obtain in the end.

**2. How it works within LLM calculations**

In actual implementation code, these three components are processed through the following steps:

1. **Measuring similarity between Q and K (score calculation)**
   The system calculates how deeply the "current word (Q)" is related to the surrounding "words (K)."
   - *Example:* For the word "I (Q)," which of the surrounding words—"school," "to," or "go"—is the most important?
2. **Determining the weights (attention degrees)**
   A higher score (weight) is assigned to the words where Q and K have high compatibility.
3. **Gathering V using weighted averaging**
   The system collects more "information (V)" from words that have high weights.
   - *Result:* The vector for the word "I" is strongly mixed with the information of the action "go."

### Calculation

By taking the inner product between each Query and Key, we compute the relevance scores:

$$
\text{score}(Q, K) = Q K^\top
$$

→ This produces a score matrix indicating **how much each word attends to every other word** (shape: $n \times n$).

### Scaling and Softmax Normalization

The scores are then normalized into a probability distribution:

$$
\text{Attention Weights} = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)
$$

Dividing by $\sqrt{d_k}$ prevents the inner product values from becoming too large, which helps stabilize the gradients during training.

![Attention scores](image/README/1761459118097.png)

### Multi-Head Attention

Here are the key characteristics of Multi-Head Attention:

- **Multiple perspectives (多様な視点):** It is like having multiple specialized "heads" analyzing the same input at the same time.
- **Diverse relationships (多様な関係性):** Each head learns to focus on different types of relationships or patterns between words. For instance, one might focus on a verb and its subject, while another captures a pronoun's reference to a distant noun.
- **Richer understanding (より豊かな理解):** By combining the insights from all the heads, the model gets a deeper, more nuanced understanding of the input data.
- **Parallel processing (並列処理):** These attention calculations happen in parallel, making the process efficient.
- **Enhanced expressiveness (表現力の向上):** This mechanism allows the model to capture complex information from the entire input sequence.

![Multi-head attention](image/README/1763166137173.png)

### Local Attention

Each token only attends to tokens within a **fixed, adjacent window** around itself. This mimics the locality bias of CNNs.

![Local attention](image/README/1763177663253.png)

### Global Attention

At the conceptual level, the CLS-token-based global attention in Vision Transformers (ViT) can be understood as playing the same functional role as global attention in sparse attention models. However, they differ in purpose, design, and implementation.

CLS token in ViT as global attention:

```text
[CLS] → [Patch₁, Patch₂, ..., Patchₙ]
```

- The CLS token attends to all image patches.
- It aggregates global visual information.
- The final CLS representation is used for classification or downstream tasks.

From a functional perspective, the CLS token behaves as a global attention node.

![Global attention](image/README/1766232218054.png)

### Local + Global Attention

I implemented this using global + local attention. Using local attention only yielded limited context; incorporating global attention allows attention to cover the entire sequence as shown below. This method, adopted by BigBird (*Big Bird: Transformers for Longer Sequences*), achieves both high computational speed (linear, $O(n)$ complexity) and strong performance.

<img src="image/README/1766232943951.png" alt="Local and global attention" width="420" style="display: block; margin: 0 auto;">

### Interpreting Attention Maps

- The **i-th row** of the attention matrix shows *"when the query is token i, which keys (tokens) it pays attention to (assigns weight to)."*
- Main patterns:
  - **Diagonal dominance** — the token mainly attends to itself or nearby tokens → local processing (common in language models).
  - **Focus on CLS / [EOS]** — capturing overall sentence context or summary (typical in classification tasks).
  - **Attention following phrase structure** — e.g., verbs strongly attending to their objects, adjectives attending to the nouns they modify (semantic relationships).
  - **Specialization across heads** — some heads focus on local relationships, while others capture long-range dependencies.

![Attention map](image/README/1761463514970.png)

### Flash Attention

**Tiling:** It breaks the large attention matrix into small blocks (tiles) that fit into SRAM. It processes these blocks one by one, avoiding the need to store a massive $N \times N$ matrix in VRAM.

**Online softmax:** It uses running statistics to calculate softmax incrementally. This allows the algorithm to combine results from different tiles accurately without seeing the whole row at once.

**Recomputation:** During the backward pass, it does not store the large attention matrix. Instead, it re-calculates it on the fly. Re-calculating is faster than reading the data back from slow HBM.

1. **The memory-saving trick**

   In standard attention, executing `torch.matmul(Q, K.T)` immediately allocates a massive amount of memory to store the score matrix. For a sequence length $N$, this requires an $N \times N$ matrix. As $N$ grows (e.g., to 100k tokens), this quadratic memory requirement quickly exceeds the capacity of even the most powerful GPUs.

2. **Online softmax: the "rescaling" strategy**

   A standard softmax requires the sum of all elements for the denominator. With tiling, the model cannot see the entire row at once. This implementation uses a correction technique: it calculates a provisional softmax based on the maximum value found in the current local block. If a larger maximum appears in a subsequent block, the algorithm uses a scaling factor (alpha) to exponentially downscale the previous results. This allows blocks to be merged seamlessly as if the entire row had been calculated at once.

3. **Reordering of computations (kernel fusion)**

   The standard sequence is: "calculate all softmax scores for the entire row, then multiply by $V$." This requires writing the large $N \times N$ matrix to HBM and reading it back. Flash Attention interleaves the softmax calculation and the multiplication with $V$ within the same block. By fusing these operations, the intermediate attention scores never need to be written to slow HBM; everything stays within the ultra-fast SRAM, drastically reducing the memory-wall bottleneck.

| Feature | Standard Attention | Flash Attention |
| :--- | :--- | :--- |
| **Memory Complexity** | Quadratic | **Linear** |
| **HBM Access** | High (reads/writes the matrix) | **Low (reads/writes only the final output)** |
| **Softmax Calculation** | One-shot (requires the full row) | **Online (block-by-block with rescaling)** |
| **Main Bottleneck** | Memory capacity (VRAM) | **Compute bound (ALU utilization)** |

![Flash Attention](image/README/1766788709446.png)

## Tokenizer

Subword tokenization decides how text is split before it reaches the model. In this experiment, **SentencePiece** was used to train a tokenizer for Japanese text segmentation on the **Livedoor News Corpus**.

**Output results:**

Before training, every character was treated as a separate token.

```text
🔹 Before Training (Character-level segmentation):
['私', 'は', '自', '然', '言', '語', '処', '理', 'を', '勉', '強', 'し', 'て', 'い', 'ま', 'す', '。']

['そ', 'の', 'ソ', 'フ', 'ト', 'ウ', 'ェ', 'ア', 'は', '多', 'く', 'の', 'ユ', 'ー', 'ザ', 'ー', 'か', 'ら', '賛', '同', 'を', '得', 'て', 'い', 'る', '。']
```

After training, the SentencePiece model produced the following segmentation results. It learned that words like **"して" (shite)** and **"から" (kara)** should be kept together as single tokens.

However, terms like **"自然言語解析" (natural language analysis)** and **"ソフトウェア" (software)** were still split into multiple parts. This is likely because such words appeared less frequently in the Livedoor dataset. With a larger training corpus, we expect the model to recognize compound words like "自然言語解析" and "ソフトウェア" as unified tokens.

```text
🔹 After Training (SentencePiece segmentation):
['▁', '私', 'は', '自', '然', '言', '語', '処', '理', 'を', '勉', '強', 'して', 'い', 'ます', '。']
['▁', 'その', 'ソ', 'フ', 'ト', 'ウ', 'ェ', 'ア', 'は', '多', 'く', 'の', 'ユ', 'ー', 'ザ', 'ー', 'から', '賛', '同', 'を', '得', 'ている', '。']
```

### Sentence Distribution

With Sentence-BERT, we can visualize sentence meaning. Below is one example.

![Sentence distribution](image/README/1766270609958.png)

Full notes: [Tokenizer](tokenizer/doc/1-tokenizer.md)

## Positional Encoding

Positional encoding gives the model a sense of order, which attention alone does not provide.

### Absolute Positional Encoding

Positional encoding captures positional relationships in language. The logic is to generate sine and cosine waves with different frequencies depending on the embedding dimension, allowing the model to recognize both short-range and long-range dependencies through the wave values.

I implemented positional encoding in PyTorch and visualized the wave patterns according to position and dimension.

![Absolute positional encoding](image/README/1761986434087.png)

### Relative Positional Encoding

Relative positional encoding teaches a model the positional relationships between tokens in a sentence. One of its main characteristics is that it maintains stable performance even when sentence length varies.

In implementation, markers representing positional information are embedded inside the attention mechanism, so that this information is incorporated when the embedding vectors are processed.

The figure below shows how relative positional information works.

![Relative positional encoding](image/README/1762062689199.png)

After learning relations using the dataset, we visualize the head weights; the horizontal axis is the token distance. With relative PE, attention basically focuses on nearby tokens, and the farther away a token is, the less attention it receives.

![Relative attention weights](image/README/1762136383941.png)

### RoPE

With RoPE, the transition of the attention score looks like this:

![RoPE attention scores](image/README/attn_animation.gif)

I compared Absolute Positional Encoding (PE) and Rotary Position Embedding (RoPE). While absolute PE explicitly encodes the position of each token within a sentence, RoPE naturally incorporates the **relative distance between tokens** into the attention computation. The visualization below shows the positional embeddings of each token for both methods.

![Absolute PE vs RoPE](image/README/1762981322548.png)

### Mini RoPE-BERT

On the OpenWebText dataset (unseen during training), the RoPE-equipped miniBERT outperformed the original miniBERT (with absolute positional embeddings) across all MLM evaluation metrics.

- MLM loss improved from 3.3113 to 2.5239.
- Pseudo-PPL improved from 27.42 to 12.48.
- Top-5 accuracy improved from 60.92% to 71.12%.

These gains suggest that the relative positional encoding provided by RoPE, combined with one additional epoch of Wikipedia-based MLM pretraining, enhanced the model's ability to understand short-context relationships (up to 512 tokens) and predict masked tokens more accurately.

In conclusion, the RoPE-based miniBERT is a more accurate masked language model than the original miniBERT on standard MLM tasks.

Implementation code: [mini_bert.py](attention/rope/src/mini_bert.py)

## Interpretability

Understanding why a model produced an output, not just what it produced.

### Inner Features

With VLM-Lens, we analyze the inner features and visualize them as a heat map.

![Inner features](image/README/1760833255365.png)

### Circuit Tracing

Recently, I read the paper "Circuit Tracing." It corresponds to a problem my users raised: "we want to know the inner reason of AI." I made a trial implementation and experiment.

- **Goal:** Visualize and verify which internal features of BERT causally contribute to which outputs.
- **Core steps:**
  1. **SAE:** Decompose BERT's MLP activations into sparse "concept features."
  2. **CLT:** Linearly reconstruct higher-layer outputs from lower-layer features, approximating inter-layer information flow.
  3. **Local Replacement Model:** Fix attention patterns and LayerNorm denominators, treating the rest as a linear approximation.
  4. **Attribution Graph:** Connect features, tokens, and logits as nodes, weighted by linear contributions (activation × gradient).
  5. **Graph Pruning:** Keep only high-contribution edges, extracting key circuits.
  6. **Feature Inhibition:** Suppress or inject important features and observe output changes to test causal contribution.
- **What you get:** You can trace, in human-interpretable circuits, how BERT uses which tokens, layers, and features to make its decisions.

<img src="https://cdn-ak.f.st-hatena.com/images/fotolife/y/yoshishinnze/20260501/20260501081009.png" alt="Circuit tracing" width="500" style="display: block; margin: 0 auto;">

The code is here: [evaluate_method/circuit_tracing](evaluate_method/circuit_tracing). The article for this experiment is here: [Circuit Tracing article](https://yoshishinnze.hatenablog.com/entry/2026/05/02/053000).

## Architectures

Model families and block-level alternatives to the standard Transformer.

### ModernBERT

I performed MLM (Masked Language Modeling) with ModernBERT on a small language dataset, then visualized the attention scores.

![ModernBERT](image/README/1762669526990.png)

### Mixture of Experts (MoE)

MoE replaces the feed-forward network with a router and a set of specialized experts. In a 4-expert experiment on a mixed set of arithmetic, logic, code, and language tasks, the MoE model converged faster than the dense baseline. Both models reached 100% accuracy, so the intended quality gap was not captured; a harder task set is the next step.

- [MoE explanation](llm/moe/doc/explanation.md)
- [MoE experiment](llm/moe/doc/experiment_1.md)

### Mamba

Mamba is a state-space alternative to attention that models sequences in linear time. The notes cover Mamba, Mamba-2, and Mamba-3.

[Mamba notes](llm/mamba/README.md)

## Selective Computation & Adaptive Depth

Not every token or prompt needs the same amount of computation. This area studies input-dependent depth: mixture-of-depths routing, early exit, layer skipping, and dynamic layer selection.

- **Mixture-of-Depths (MoD):** The reduced experiment reached 97.4–98.8% router accuracy, but the paper's difficulty-routing advantage was not reproduced at 5M parameters / 46M tokens.
- **Dynamic layer selection:** The oracle beats the static `c=8` baseline by +0.075 ROUGE-L at β=8, but it needs 47.9% of the layers versus 23.3% in the paper.
- **Router-Tuning:** On a 0.5B Qwen model, perplexity rose from 14.04 to 18.59 (+32%) while the speedup was only 3–6% — a negative result on the compute/quality trade-off.
- **LayerSkip:** Up to 2.16× summarization speedup without quality loss (ACL 2024).

[Area index](selective_layer/readme.md) · [MoD experiment](selective_layer/mixture_depth/doc/experiment_v1.md) · [Router-Tuning](selective_layer/router_tuning/experiment.md) · [LayerSkip](selective_layer/layer_skip/readme.md)

## LLM Implementation & Training

End-to-end implementations and training recipes, from a GPT/LLaMA-style decoder to memory-efficient fine-tuning and retrieval.

### GPT / LLaMA from Scratch

Decoder-only implementations and training scripts, including attention masking, tokenization, SwiGLU, and architecture modifications.

- [GPT implementation notes](llm/gpt_make/doc/architecture.md)
- [LLaMA implementation notes](llm/llama_make/doc/architecture.md)

### Hybrid Sparse Attention + RoPE

A custom BERT-style encoder that combines local window attention, global attention, and RoPE.

Key features:

- PE is RoPE.
- Attention is hybrid (local + global).
- Normalization is LayerNorm.

![Hybrid sparse attention architecture](image/README/1763850597068.png)

The training process is shown below; the loss becomes roughly constant as training proceeds.

- [Implementation and MoE notes](llm/readme_llm.md)
- [New architecture code](llm/new_architecture/)

### Fine-tuning and QLoRA

Full fine-tuning, instruction tuning, PEFT/LoRA, and QLoRA, including memory-saving techniques for small GPUs. The goal is to use these techniques to train LLMs that generate sentences.

<img src="image/README/learning_llm.png" alt="LLM tuning overview" width="500" style="display: block; margin: 0 auto;">

- [QLoRA notes](llm/fine-tuning-light/doc/qlora.md)
- [Fine-tuning overview](docs/11-fine-tuning.md)
- [Parameter-efficient fine-tuning](docs/12-retain-cost-fine-tuning.md)

### RAG / GraphRAG / Agentic RAG

Retrieval-augmented generation notes: chunking, reranking, graph databases, entity resolution, and agentic retrieval.

- [GraphRAG](llm/rag/doc/2_graph_rag.md)
- [Agentic RAG](llm/rag/doc/10_agentic_rag.md)
- [RAG scheme selection](llm/rag/doc/11_choice_scheme.md)

## Alignment & Preference Optimization

Aligning model behavior with human preferences: the classic RLHF pipeline and its simpler successors.

- **RLHF:** SFT → reward model → PPO. The Colab/T4 setup trains a small model end-to-end in about one hour.
- **DPO family:** DPO is the de facto default; IPO adds regularization, KTO uses binary labels, and ORPO merges SFT with preference optimization.
- **GRPO / verifiable rewards:** Group-relative advantages remove the critic, and verifiable rewards provide automatic supervision for reasoning tasks.

[RLHF notes](RLHF/README.md) · [RL for LLMs](adaptive_learning/doc/1_RL.md) · [GRPO theory](docs/25_causal_GRPO_works.md) · [Incentivizing reasoning](docs/18-Incentivizing%20Reasoning%20Capability.md)

## Agents

LLMs as controllers that plan, call tools, and react to observations.

- **ReAct:** interleaves reasoning traces with actions.
- **Tool use:** MCP-based tool calling and local agent runtimes.
- **Multi-agent:** AgentScope for orchestration and message passing.

[Agent guide](agent/doc/2_ai_agent.md) · [ReAct implementation](agent/react/) · [ReAct article](articles/agentic_react_thought.md) · [AgentScope article](articles/agentscope_introduction.md)

## World Models

Learning a predictive model of the environment for planning and imagination.

- **Concepts and methods:** RSSM, JEPA, and related approaches.
- **Implementations:** three model iterations (`model_v1.py`–`model_v3.py`) plus a stealth route planner as a small application.

[World model concept](world_model/0_world_model.md) · [Methods](world_model/world_model_method.md) · [View synthesis](world_model/view_shed.md)

## Knowledge Distillation

Transferring a teacher's soft outputs or intermediate features to a smaller student.

- **Response-based distillation:** match the teacher's output distribution.
- **Feature-based distillation:** match intermediate representations through a regressor.

In the MNIST experiment, response-based distillation beat feature-based distillation, contrary to the common assumption. The result suggests that feature-based distillation needs a harder task or a larger capacity gap to pay off.

[Knowledge distillation notes](knoeledge_distillation/doc/1-summary.md) · [Distillation methods](knoeledge_distillation/doc/2-distillation.md) · [Response vs feature experiment](knoeledge_distillation/src/3-feature_based/docs/experiment.md)

## Vision

Vision work started with ViT and expanded into geometry, segmentation, and generative models.

### ViT

First, apply patching to the original image.

![ViT patching](image/README/1760853369164.png)

The prediction of the trained ViT. ViT is trained on CIFAR-10.

![ViT prediction](image/README/1760993518301.png)

Full notes: [ViT explanation](vision_ai/vit/explanation.md)

### 3D Vision & Geometry

Camera models, feature points, homography, and attitude estimation.

- [COLMAP](vision_ai/colmap/what_is_colmap.md)
- [Feature points](vision_ai/feature_point/feature_point.md)
- [Homography matrix](vision_ai/homographi_matrix/README.md)
- [Attitude calculation](vision_ai/attitude/calc_attitude.md)

### Segmentation: SAM2 / HQ-SAM

Notes on promptable segmentation with SAM2 and HQ-SAM.

[SAM2 + HQ-SAM article](articles/introduction_sam2_hq.md)

### Generative Models: VAE and LDM

Variational autoencoders and latent diffusion models, with implementations and notes.

- [VAE notes](vision_ai/vae/vae_is.md)
- [Latent diffusion model](vision_ai/latent_diffusion_model/latent_diffusion_model.md)

### CNNs and Semantic Search

Classic CNN building blocks, ResNet, and image retrieval.

- [Image CNN](vision_ai/image_cnn/explanation.md)
- [ResNet](vision_ai/resnet/model.py)
- [Semantic search](vision_ai/image_semantic_search/)

## Multi-modal

Combining modalities beyond vision-language: cross-attention fusion and industrial anomaly detection.

- **Cross-attention:** fusing image and signal features for fault diagnosis.
- **Anomaly detection:** design notes for multi-modal inspection.
- In the referenced motor fault-diagnosis paper, a lightweight ShuffleNetV2 model with STFT features reports 98.856% accuracy.

[Cross-attention](multi-modal/document/cross-atten.md) · [Anomaly detection](multi-modal/document/anormaly-detect.md)

## VLM

VLMs (Vision-Language Models) enable visual recognition tasks by combining LLMs with multimodal models such as CLIP. In this repository, we confirmed that visual recognition can be achieved by training the integration of LLMs and CLIP through mechanisms such as Q-Formers or MLP adapters.

<img src="vlm/src/mlp_adapter/image/README/1774083511417.png" alt="VLM MLP adapter" width="500" style="display: block; margin: 0 auto;">

```text
with A dog looking the master
```

[VLM Trials](vlm/src)

## Evaluation & Tooling

Tools for monitoring training, evaluating LLM/VLM outputs, and inspecting internal features.

<img src="image/README/1766892353438.png" alt="AI tools" width="500" style="display: block; margin: 0 auto;">

[AI tools](https://shinichi0713.github.io/LLM-fundamental-study/evaluate_method)

### Evaluation Tools

| Tool | What it does | Entry point |
| --- | --- | --- |
| TensorBoard | Loss, weight, gradient, and PR-curve visualization | [tensor_board/explanation.md](evaluate_method/tensor_board/explanation.md) |
| LLM Eval Dashboard | OpenAI-compatible API benchmarking (quality, speed, cost) in C++17 | [llm_eval_dashboard/README.md](evaluate_method/llm_eval_dashboard/README.md) |
| VLM Eval | VLMEvalKit-based VLM evaluation workflow | [vlm_eval/docs/README.md](evaluate_method/vlm_eval/docs/README.md) |
| KD-Mate | Knowledge-distillation evaluation utilities | [KD-Mate/](evaluate_method/KD-Mate/) |
| Faithfulness | Notes on hallucination causes and faithfulness | [Faithfulness/doc/methods.md](evaluate_method/Faithfulness/doc/methods.md) |
| Inner-feature / VLM-Lens | Interpretability papers and activation visualization | [inner-feature/papers.md](evaluate_method/inner-feature/papers.md) |
| Circuit Tracing | SAE/CLT attribution graphs for BERT | [circuit_tracing/README.md](evaluate_method/circuit_tracing/README.md) |
| Catastrophic Forgetting | Concept, history, and measurement | [catastrophic_forget/doc/waht_about.md](evaluate_method/catastrophic_forget/doc/waht_about.md) |

### Monitoring Training with TensorBoard

To monitor neural network training effectively, analyzing the distribution of parameters like weights and gradients is crucial for diagnosing "black box" behavior. By using tools like TensorBoard to visualize histograms, developers can detect critical issues such as vanishing or exploding gradients and identify whether the model is healthily adapting to data. Healthy training typically shows a rigid initial distribution evolving into a smooth normal distribution, whereas abnormal shapes signal the need for adjustments in learning rates or initialization. Ultimately, parameter analysis provides the necessary transparency to ensure that a model is not only learning efficiently but also building a reliable logical foundation.

![TensorBoard histograms](image/README/1768653388108.png)

## Learning Materials

Books, articles, and datasets that support the experiments.

### Books

[LLM Math Lessons](books/llm-math-lessons/intro.md) is a work-in-progress manuscript that builds the mathematics of LLMs from vectors and matrices through softmax, gradients, loss, normalization, attention, RoPE, and perplexity. The [learning map](books/llm-math-lessons/appendix-learning-map.md) shows the dependency order.

### Articles

Standalone technical notes not tied to a single experiment:

- **LLM internals:** [attention mechanism](articles/llm_attention_mechanism.md) · [RoPE](articles/rotary_positional_embedding_rope.md) · [perplexity](articles/what_perplexity_is.md)
- **Systems:** [unified compute device architecture](articles/compute_unified_device_arch.md) · [building an image](articles/how_build_image.md)
- **Agents:** [ReAct](articles/agentic_react_thought.md) · [AgentScope](articles/agentscope_introduction.md) · [OpenCode + Gemini setup](articles/opencode_gemini_setup.md)
- **Retrieval / entity resolution:** [end-to-end ER](articles/end-to-end_entity_resolution.md) · [incremental multi-source ER](articles/multi_entity_resolution.md) · [recall-oriented understudy](articles/recall_oriented_understudy.md)
- **Vision / math:** [SAM2 + HQ-SAM](articles/introduction_sam2_hq.md) · [quaternion calculation](articles/quaternion_calculation.md)
- **Reinforcement learning:** [RL with VR](articles/reinforcement_learning_with_vr.md)

### Datasets

Links to public datasets and a small pandas exercise on customer data.

[datasets_public](datasets_public/README.md)

## References

### NLP Colloquium

This site supplies LLM researchers' insight. We must study it.

[NLP Colloquium](https://www.youtube.com/watch?v=NatwshCTe_4)

### PyTorch Environment

At first, check version compatibility.

[PyTorch installation guide](https://pytorch.org/get-started/locally/)

## Blog

I publish technical articles focused on LLM-related techniques on my blog. Feel free to visit and have a read.

[Writer's blog](https://yoshishinnze.hatenablog.com/)
