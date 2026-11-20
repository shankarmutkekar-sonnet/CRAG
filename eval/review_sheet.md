# Review sheet for eval/questions_new.json

Passages below are *retrieval aids*, not proof. For anything you cannot confirm here, check the PDF in `Papers/`.


---
## 1. [comparison] How does FlashAttention's approach to speeding up attention differ from PagedAttention's approach to memory efficiency?
**Status:** `reviewed`

**Reference answer:** FlashAttention is IO-aware: it tiles the attention computation to cut reads/writes between GPU HBM and SRAM, giving exact attention that is faster and uses less memory. PagedAttention targets serving: it stores the KV cache in non-contiguous fixed-size blocks, like OS paging, to avoid fragmentation and allow larger batches.

**Gold papers:** FlashAttention; Efficient Memory Management for LLM Serving with PagedAttention (vLLM)

- [ ] Gold papers: all needed ones listed, none unnecessary
- [ ] Every claim in the reference is supported by the papers (numbers, names, direction of findings)
- [ ] Question is unambiguous and answerable from the corpus alone
- [ ] Reference is short (1-3 sentences) and contains the key facts a grader should look for

**Best-matching passages in _FlashAttention_** (for the reference text):
> p.1: Transformers are slow and memory-hungry on long sequences, since the time and memory complexity of self-attention are quadratic in sequence length. Approximate attention methods have attempted to address this problem by trading offmodel quality to reduce the compute complexity, but often do not achieve wall-clock speedup. We argue that a missing principle is making attention algorithms IOaware—accounting for reads an…

> p.1: Right: Speedup over the PyTorch implementation of attention on GPT-2. FlashAttention does not read and write the large N× Nattention matrix to HBM, resulting in an 7.6× speedup on the attention computation. GPUs, compute speed has out-paced memory speed [61, 62, 63], and most operations in Transformers are bottlenecked by memory accesses [43]. IO-aware algorithms have been critical for similar memory-bound operations…

**Best-matching passages in _Efficient Memory Management for LLM Serving with PagedAttention (vLLM)_** (for the reference text):
> p.1: LLM services often use advanced decoding algorithms, such as parallel sampling and beam search, that generate multiple outputs per request. In these scenarios, the request consists of multiple sequences that can partially share their KV cache. However, memory sharing is not possible in the existing systems because the KV cache of the sequences is stored in separate contiguous spaces. To address the above limitations,…

> p.5: We show an example of PagedAttention in Fig. 5: The key and value vectors are spread across three blocks, and the three blocks are not contiguous on the physical memory. At each time, the kernel multiplies the query vector qiof the query token (“forth”) and the key vectors Kjin a block (e.g., key vectors of “Four score and seven” for block 0) to compute the attention scoreAij, and later multipliesAijwith the value ve…


---
## 2. [comparison] How do LLaMA's model-size and training-token choices reflect the Chinchilla compute-optimal findings?
**Status:** `reviewed`

**Reference answer:** Chinchilla argues model size and training tokens should scale equally for a compute budget, so large models were undertrained. LLaMA follows the spirit by training comparatively small models on far more tokens (e.g. 7B-13B on ~1T tokens, 65B on ~1.4T), prioritising inference cost.

**Gold papers:** LLaMA; Training Compute-Optimal LLMs

- [ ] Gold papers: all needed ones listed, none unnecessary
- [ ] Every claim in the reference is supported by the papers (numbers, names, direction of findings)
- [ ] Question is unambiguous and answerable from the corpus alone
- [ ] Reference is short (1-3 sentences) and contains the key facts a grader should look for

**Best-matching passages in _LLaMA_** (for the reference text):
> p.1: However, this objective disregards the inference budget, which becomes critical when serving a language model at scale. In this context, given a target level of performance, the preferred model is not the fastest to train but the fastest at inference, and although it may be cheaper to train a large model to reach a certain level of ∗Equal contribution. Correspondence: {htouvron, thibautlav,gizacard,egrave,glample}@me…

> p.1: LLaMA-33B and LLaMA- 65B were trained on 1.4T tokens. The smaller models were trained on 1.0T tokens. All models are trained with a batch size of 4M tokens. steps, and vary the learning rate and batch size with the size of the model (see Table 2 for details). 2.4 Efficient implementation We make several optimizations to improve the training speed of our models. First, we use an efficient implementation of the causal…

**Best-matching passages in _Training Compute-Optimal LLMs_** (for the reference text):
> p.9: Based on our analysis in Section 3, the optimal model size for the Gopher compute budget is somewhere between 40 and 70 billion parameters. We test this hypothesis by training a model on the larger end of this range—70B parameters—for 1.4T tokens, due to both dataset and computational efficiency considerations. In this section we compare this model, which we call Chinchilla, to Gopher and other LLMs. Both Chinchilla…

> p.15: All three approaches predict that Gopher is substantially over-sized and estimate that for the same compute budget a smaller model trained on more data will perform better. We directly test this hypothesis by training Chinchilla, a 70B parameter model, and show that it outperforms Gopher and even larger models on nearly every measured evaluation task. Whilst our method allows us to make predictions on how to scale la…


---
## 3. [comparison] How does MemGPT's way of handling limited context differ from retrieval-augmented generation?
**Status:** `reviewed`

**Reference answer:** MemGPT is OS-inspired: the LLM itself manages tiered memory via function calls, moving data between a limited main context and external storage. RAG uses a retriever to fetch passages from a fixed index by similarity for each query and conditions the generator on them; the model does not manage memory.

**Gold papers:** MemGPT; Retrieval-Augmented Generation

- [ ] Gold papers: all needed ones listed, none unnecessary
- [ ] Every claim in the reference is supported by the papers (numbers, names, direction of findings)
- [ ] Question is unambiguous and answerable from the corpus alone
- [ ] Reference is short (1-3 sentences) and contains the key facts a grader should look for

**Best-matching passages in _MemGPT_** (for the reference text):
> p.2: In MemGPT, a fixed-context LLM processor is augmented with a hierarchical memory system and functions that let it manage its own memory. The LLM’s prompt tokens (inputs), or main context, consist of the system instructions, working context, and a FIFO queue. The LLM completion tokens (outputs) are interpreted as function calls by the function executor. MemGPT uses functions to move data between main context and exter…

> p.3: MemGPT orchestrates data movement between main context and external context via function calls that are generated by the LLM processor. Memory edits and retrieval are entirely self-directed: MemGPT autonomously updates and searches through its own memory based on the current context. For instance, it can decide when to move items between contexts (e.g. when the conversation history is becoming too long, as show in Fi…

**Best-matching passages in _Retrieval-Augmented Generation_** (for the reference text):
> p.5: Table 5 shows that RAG-Sequence’s generations are more diverse than RAG-Token’s, and both are significantly more diverse than BART without needing any diversity-promoting decoding. Retrieval Ablations A key feature of RAG is learning to retrieve relevant information for the task. To assess the effectiveness of the retrieval mechanism, we run ablations where we freeze the retriever during training. As shown in Table 6…

> p.1: For query x, we use Maximum Inner Product Search (MIPS) to find the top-K documents zi. For final prediction y, we treat z as a latent variable and marginalize over seq2seq predictions given different documents. but have only explored open-domain extractive question answering. Here, we bring hybrid parametric and non-parametric memory to the “workhorse of NLP,” i.e. sequence-to-sequence (seq2seq) models. We endow pre…


---
## 4. [comparison] How do QLoRA and DPO each change the standard way of fine-tuning large language models?
**Status:** `reviewed`

**Reference answer:** They address different problems. QLoRA makes fine-tuning memory-efficient by training LoRA adapters on a 4-bit quantized frozen base model. DPO changes the alignment objective: it optimises the policy directly on preference pairs with a classification-style loss, avoiding a separate reward model and RL loop.

**Gold papers:** QLoRA; Direct Preference Optimization (DPO)

- [ ] Gold papers: all needed ones listed, none unnecessary
- [ ] Every claim in the reference is supported by the papers (numbers, names, direction of findings)
- [ ] Question is unambiguous and answerable from the corpus alone
- [ ] Reference is short (1-3 sentences) and contains the key facts a grader should look for

**Best-matching passages in _QLoRA_** (for the reference text):
> p.3: With gradient checkpointing [9], the input gradients reduce to an average of 18 MB per sequence making them more memory intensive than all LoRA weights combined. In comparison, the 4-bit base model consumes 5,048 MB of memory. This highlights that gradient checkpointing is important but also that aggressively reducing the amount of LoRA parameter yields only minor memory benefits. This means we can use more adapters…

> p.3: QLORA. Using the components described above, we define QLORA for a single linear layer in the quantized base model with a single LoRA adapter as follows: YBF16 = XBF16doubleDequant(cFP32 1 , ck-bit 2 , WNF4) + XBF16LBF16 1 LBF16 2 , (5) where doubleDequant(·) is defined as: doubleDequant(cFP32 1 , ck-bit 2 , Wk-bit) = dequant(dequant(cFP32 1 , ck-bit 2 ), W4bit) = WBF16, (6) We use NF4 for W and FP8 for c2. We use a…

**Best-matching passages in _Direct Preference Optimization (DPO)_** (for the reference text):
> p.1: While existing methods typically steer LMs to match human preferences using reinforcement learning (RL), ∗Equal contribution; more junior authors listed earlier. 37th Conference on Neural Information Processing Systems (NeurIPS 2023). arXiv:2305.18290v3 [cs.LG] 29 Jul 2024 Figure 1: DPO optimizes for human preferences while avoiding reinforcement learning. Existing methods for fine-tuning language models with human f…

> p.1: However, while existing methods use the preference model to define a preference loss to train a reward model and then train a policy that optimizes the learned reward model, DPO uses a change of variables to define the preference loss as a function of the policy directly. Given a dataset of human preferences over model responses, DPO can therefore optimize a policy using a simple binary cross entropy objective, produ…


---
## 5. [comparison] How do BERT and the original Transformer differ in which parts of the architecture they use?
**Status:** `reviewed`

**Reference answer:** The original Transformer is an encoder-decoder for sequence transduction. BERT uses only the encoder stack, bidirectional self-attention, pre-trained with masked language modeling and next sentence prediction, then fine-tuned per task.

**Gold papers:** BERT; Attention Is All You Need

- [ ] Gold papers: all needed ones listed, none unnecessary
- [ ] Every claim in the reference is supported by the papers (numbers, names, direction of findings)
- [ ] Question is unambiguous and answerable from the corpus alone
- [ ] Reference is short (1-3 sentences) and contains the key facts a grader should look for

**Best-matching passages in _BERT_** (for the reference text):
> p.2: There are two steps in our framework: pre-training and fine-tuning. During pre-training, the model is trained on unlabeled data over different pre-training tasks. For finetuning, the BERT model is first initialized with the pre-trained parameters, and all of the parameters are fine-tuned using labeled data from the downstream tasks. Each downstream task has separate fine-tuned models, even though they are initialized…

> p.2: BERTBASE was chosen to have the same model size as OpenAI GPT for comparison purposes. Critically, however, the BERT Transformer uses bidirectional self-attention, while the GPT Transformer uses constrained self-attention where every token can only attend to context to its left.4 1https://github.com/tensorflow/tensor2tensor 2http://nlp.seas.harvard.edu/2018/04/03/attention.html 3In all cases we set the feed-forward/f…

**Best-matching passages in _Attention Is All You Need_** (for the reference text):
> p.2: In the following sections, we will describe the Transformer, motivate self-attention and discuss its advantages over models such as [17, 18] and [9]. 3 Model Architecture Most competitive neural sequence transduction models have an encoder-decoder structure [5, 2, 35]. Here, the encoder maps an input sequence of symbol representations (x1, ..., xn) to a sequence of continuous representations z = (z1, ..., zn). Given…

> p.10: In this work, we presented the Transformer, the first sequence transduction model based entirely on attention, replacing the recurrent layers most commonly used in encoder-decoder architectures with multi-headed self-attention. For translation tasks, the Transformer can be trained significantly faster than architectures based on recurrent or convolutional layers. On both WMT 2014 English-to-German and WMT 2014 Englis…


---
## 6. [comparison] How do Chain-of-Thought prompting and Toolformer differ in how they handle arithmetic limitations of language models?
**Status:** `reviewed`

**Reference answer:** Chain-of-Thought prompts the model with exemplars containing intermediate reasoning steps so it reasons in text. Toolformer instead teaches the model, via self-supervised fine-tuning, to call external tools such as a calculator API and use the results.

**Gold papers:** Chain-of-Thought Prompting; Toolformer

- [ ] Gold papers: all needed ones listed, none unnecessary
- [ ] Every claim in the reference is supported by the papers (numbers, names, direction of findings)
- [ ] Question is unambiguous and answerable from the corpus alone
- [ ] Reference is short (1-3 sentences) and contains the key facts a grader should look for

**Best-matching passages in _Chain-of-Thought Prompting_** (for the reference text):
> p.4: Variable compute only. Another intuition is that chain of thought allows the model to spend more computation (i.e., intermediate tokens) on harder problems. To isolate the effect of variable computation from chain-of-thought reasoning, we test a configuration where the model is prompted to output a only sequence of dots (. . .) equal to the number of characters in the equation needed to solve the problem. This varian…

> p.2: Figure 1 shows an example of a model producing a chain of thought to solve a math word problem that it would have otherwise gotten incorrect. The chain of thought in this case resembles a solution and can interpreted as one, but we still opt to call it a chain of thought to better capture the idea that it mimics a step-by-step thought process for arriving at the answer (and also, solutions/explanations typically come…

**Best-matching passages in _Toolformer_** (for the reference text):
> p.9: In contrast, the self-supervised nature of Toolformer enables it to learn how and when to use tools without requiring a specific prompt that shows task-specific examples of how a tool could be used. Perhaps most closely related to our work is TALM (Parisi et al., 2022), an approach that uses a similar self-supervised objective for teaching a model to use a calculator and a search engine, but explores this only in set…

> p.11: While our approach enables LMs to learn how to use a variety of tools in a self-supervised way, there are some clear limitations to what can be achieved with our method in its current form. One such limitation is the inability of Toolformer to use tools in a chain (i.e., using the output of one tool as an input for another tool). This is due to the fact that API calls for each tool are generated independently; as a c…


---
## 7. [comparison] How does RAGAS evaluate answers compared with how the GraphRAG paper evaluates them?
**Status:** `reviewed`

**Reference answer:** RAGAS provides reference-free metrics such as faithfulness, answer relevance and context relevance computed with an LLM. The GraphRAG paper uses LLM-judged head-to-head comparisons of answers on criteria such as comprehensiveness and diversity for global sensemaking questions.

**Gold papers:** Ragas; Microsoft GraphRAG

- [ ] Gold papers: all needed ones listed, none unnecessary
- [ ] Every claim in the reference is supported by the papers (numbers, names, direction of findings)
- [ ] Question is unambiguous and answerable from the corpus alone
- [ ] Reference is short (1-3 sentences) and contains the key facts a grader should look for

**Best-matching passages in _Ragas_** (for the reference text):
> p.5: We have highlighted the need for automated reference-free evaluation of RAG systems. In particular, we have argued the need for an evaluation framework that can assess faithfulness (i.e. is the answer grounded in the retrieved context), answer relevance (i.e. does the answer address the question) and context relevance (i.e. is the retrieved context sufficiently focused). To support the development of such a framework…

> p.5: It penalizes the present of redundant information or incomplete answers given a question. Given an question and answer, rank each answer based on Answer Relevancy. question: [question] answer 1: [answer 1] answer 2: [answer 2] The results in Table 1 show that our proposed metrics are much closer aligned with the human judgements than the predictions from the two baselines. For faithfulness, the Ragas prediction are i…

**Best-matching passages in _Microsoft GraphRAG_** (for the reference text):
> p.1: Together, these community summaries provide global descriptions and insights over the corpus. Finally, GraphRAG answers queries through map-reduce processing of community summaries; in the map step, the summaries are used to provide partial answers to the query independently and in parallel, then in the reduce step, the partial answers are combined and used to generate a final global answer. The GraphRAG method and i…

> p.2: Community detection (e.g., Leiden, Traag et al., 2019) is used to partition the graph index into groups of elements (nodes, edges, covariates) that the LLM can summarize in parallel at both indexing time and query time. The “global answer” to a given query is produced using a final round of query-focused summarization over all community summaries reporting relevance to that query. generated texts such as “fluency” (W…


---
## 8. [multihop] Using the findings of the scaling-laws and compute-optimal papers, why might GPT-3 be considered undertrained?
**Status:** `reviewed`

**Reference answer:** GPT-3 has 175B parameters but was trained on about 300B tokens. The compute-optimal analysis (Chinchilla) finds parameters and tokens should scale equally (roughly 20 tokens per parameter), so models like GPT-3 are undertrained; this contrasts with Kaplan et al.'s advice to grow model size faster than data.

**Gold papers:** Scaling Laws for Neural Language Models; Training Compute-Optimal LLMs; GPT-3

- [ ] Gold papers: all needed ones listed, none unnecessary
- [ ] Every claim in the reference is supported by the papers (numbers, names, direction of findings)
- [ ] Question is unambiguous and answerable from the corpus alone
- [ ] Reference is short (1-3 sentences) and contains the key facts a grader should look for

**Best-matching passages in _Scaling Laws for Neural Language Models_** (for the reference text):
> p.2: (Section 5.1) Taken together, these results show that language modeling performance improves smoothly and predictably as we appropriately scale up model size, data, and compute. We expect that larger language models will perform better and be more sample efficient than current models. 3 Larger models require fewer samples to reach the same performance 10 8 6 4 The optimal model size grows smoothly with the loss targe…

> p.4: L(D) = (Dc/D)αD ; αD ∼0.095, Dc ∼5.4 × 1013 (tokens) (1.2) 3. When training with a limited amount of compute, a sufficiently large dataset, an optimally-sized model, and a sufficiently small batch size (making optimal3 use of compute): L(Cmin) =  Cmin c /Cmin αmin C ; αmin C ∼0.050, Cmin c ∼3.1 × 108 (PF-days) (1.3) 3We also observe an empirical power-law trend with the training compute C (Figure 1) while training a…

**Best-matching passages in _Training Compute-Optimal LLMs_** (for the reference text):
> p.1: Instead, we find that model size and the number of training tokens should be scaled in equal proportions. Following Kaplan et al. (2020) and the training setup of GPT-3 (Brown et al., 2020), many of the recently trained large models have been trained for approximately 300 billion tokens (Table 1), in line with the approach of predominantly increasing model size when increasing compute. Corresponding authors: {jordanh…

> p.1: We introduce Chinchilla, a substantially smaller model, trained for much longer than 300B tokens. Model Size (# Parameters) Training Tokens LaMDA (Thoppilan et al., 2022) 137 Billion 168 Billion GPT-3 (Brown et al., 2020) 175 Billion 300 Billion Jurassic (Lieber et al., 2021) 178 Billion 300 Billion Gopher (Rae et al., 2021) 280 Billion 300 Billion MT-NLG 530B (Smith et al., 2022) 530 Billion 270 Billion Chinchilla…

**Best-matching passages in _GPT-3_** (for the reference text):
> p.3: This essentially accepts a small amount of overfitting in exchange for higher quality training data. 2https://commoncrawl.org/the-data/ 8 Figure 2.2: Total compute used during training. Based on the analysis in Scaling Laws For Neural Language Models [KMH+20] we train much larger models on many fewer tokens than is typical. As a consequence, although GPT-3 3B is almost 10x larger than RoBERTa-Large (355M params), bot…

> p.3: All models were trained for a total of 300 billion tokens. 2.1 Model and Architectures We use the same model and architecture as GPT-2 [RWC+19], including the modified initialization, pre-normalization, and reversible tokenization described therein, with the exception that we use alternating dense and locally banded sparse attention patterns in the layers of the transformer, similar to the Sparse Transformer [CGRS19]…


---
## 9. [multihop] How could LoRA be used to cheaply instruction-tune a LLaMA model, and what does QLoRA add?
**Status:** `reviewed`

**Reference answer:** LoRA freezes the pre-trained LLaMA weights and trains small low-rank adapter matrices, cutting trainable parameters and memory. QLoRA additionally quantizes the frozen base model to 4-bit (NF4, double quantization, paged optimizers), enabling fine-tuning of very large LLaMA models such as 65B on a single GPU.

**Gold papers:** LORA; LLaMA; QLoRA

- [ ] Gold papers: all needed ones listed, none unnecessary
- [ ] Every claim in the reference is supported by the papers (numbers, names, direction of findings)
- [ ] Question is unambiguous and answerable from the corpus alone
- [ ] Reference is short (1-3 sentences) and contains the key facts a grader should look for

**Best-matching passages in _LORA_** (for the reference text):
> p.1: LoRA possesses several key advantages. • A pre-trained model can be shared and used to build many small LoRA modules for different tasks. We can freeze the shared model and efficiently switch tasks by replacing the matrices A and B in Figure 1, reducing the storage requirement and task-switching overhead significantly. • LoRA makes training more efficient and lowers the hardware barrier to entry by up to 3 times when…

> p.1: When we need to switch to another downstream task, we can recover W0 by subtracting BA and then adding a different B′A′, a quick operation with very little memory overhead. Critically, this 2They represent a negligible number of parameters compared to weights. 3An inevitability when adapting to hard tasks. 4 guarantees that we do not introduce any additional latency during inference compared to a fine-tuned model by…

**Best-matching passages in _LLaMA_** (for the reference text):
> p.1: The resulting models, called LLaMA, ranges from 7B to 65B parameters with competitive performance compared to the best existing LLMs. For instance, LLaMA-13B outperforms GPT-3 on most benchmarks, despite being 10× smaller. We believe that this model will help democratize the access and study of LLMs, since it can be run on a single GPU. At the higher-end of the scale, our 65B-parameter model is also competitive with…

> p.1: For majority voting, we use the same setup as Minerva, with k = 256 samples for MATH and k = 100 for GSM8k (Minerva 540B uses k = 64 for MATH and and k = 40 for GSM8k). LLaMA-65B outperforms Minerva 62B on GSM8k, although it has not been fine-tuned on mathematical data. docstring. The model needs to generate a Python program that fits the description and satisfies the test cases. In Table 8, we compare the pass@1 sco…

**Best-matching passages in _QLoRA_** (for the reference text):
> p.3: QLORA. Using the components described above, we define QLORA for a single linear layer in the quantized base model with a single LoRA adapter as follows: YBF16 = XBF16doubleDequant(cFP32 1 , ck-bit 2 , WNF4) + XBF16LBF16 1 LBF16 2 , (5) where doubleDequant(·) is defined as: doubleDequant(cFP32 1 , ck-bit 2 , Wk-bit) = dequant(dequant(cFP32 1 , ck-bit 2 ), W4bit) = WBF16, (6) We use NF4 for W and FP8 for c2. We use a…

> p.1: We present QLORA, an efficient finetuning approach that reduces memory usage enough to finetune a 65B parameter model on a single 48GB GPU while preserving full 16-bit finetuning task performance. QLORA backpropagates gradients through a frozen, 4-bit quantized pretrained language model into Low Rank Adapters (LoRA). Our best model family, which we name Guanaco, outperforms all previous openly released models on the…


---
## 10. [multihop] What common idea do PagedAttention and MemGPT borrow from operating systems, and at what level does each apply it?
**Status:** `reviewed`

**Reference answer:** Both borrow virtual memory ideas from operating systems. PagedAttention applies paging at the system level to manage the GPU KV cache in blocks. MemGPT applies hierarchical memory at the LLM context level, with the model moving information between main context and external storage.

**Gold papers:** Efficient Memory Management for LLM Serving with PagedAttention (vLLM); MemGPT

- [ ] Gold papers: all needed ones listed, none unnecessary
- [ ] Every claim in the reference is supported by the papers (numbers, names, direction of findings)
- [ ] Question is unambiguous and answerable from the corpus alone
- [ ] Reference is short (1-3 sentences) and contains the key facts a grader should look for

**Best-matching passages in _Efficient Memory Management for LLM Serving with PagedAttention (vLLM)_** (for the reference text):
> p.1: LLM services often use advanced decoding algorithms, such as parallel sampling and beam search, that generate multiple outputs per request. In these scenarios, the request consists of multiple sequences that can partially share their KV cache. However, memory sharing is not possible in the existing systems because the KV cache of the sequences is stored in separate contiguous spaces. To address the above limitations,…

> p.5: Contiguous logical pages can correspond to non-contiguous physical memory pages, allowing user programs to access memory as though it were contiguous. Moreover, physical memory space needs not to be fully reserved in advance, enabling the OS to dynamically allocate physical pages as needed. vLLM uses the ideas behind virtual memory to manage the KV cache in an LLM service. Enabled by PagedAttention, we organize the K…

**Best-matching passages in _MemGPT_** (for the reference text):
> p.2: In MemGPT, a fixed-context LLM processor is augmented with a hierarchical memory system and functions that let it manage its own memory. The LLM’s prompt tokens (inputs), or main context, consist of the system instructions, working context, and a FIFO queue. The LLM completion tokens (outputs) are interpreted as function calls by the function executor. MemGPT uses functions to move data between main context and exter…

> p.3: MemGPT orchestrates data movement between main context and external context via function calls that are generated by the LLM processor. Memory edits and retrieval are entirely self-directed: MemGPT autonomously updates and searches through its own memory based on the current context. For instance, it can decide when to move items between contexts (e.g. when the conversation history is becoming too long, as show in Fi…


---
## 11. [multihop] How do BERT, GPT-3 and InstructGPT each adapt a pre-trained model to downstream tasks?
**Status:** `reviewed`

**Reference answer:** BERT fine-tunes all parameters with a small task-specific output layer. GPT-3 uses few-shot in-context prompting with no gradient updates. InstructGPT fine-tunes with human demonstrations (supervised) and then reinforcement learning from human feedback using a reward model.

**Gold papers:** BERT; GPT-3; Training language models to follow instructions

- [ ] Gold papers: all needed ones listed, none unnecessary
- [ ] Every claim in the reference is supported by the papers (numbers, names, direction of findings)
- [ ] Question is unambiguous and answerable from the corpus alone
- [ ] Reference is short (1-3 sentences) and contains the key facts a grader should look for

**Best-matching passages in _BERT_** (for the reference text):
> p.2: The same pre-trained model parameters are used to initialize models for different down-stream tasks. During fine-tuning, all parameters are fine-tuned. [CLS] is a special symbol added in front of every input example, and [SEP] is a special separator token (e.g. separating questions/answers). ing and auto-encoder objectives have been used for pre-training such models (Howard and Ruder, 2018; Radford et al., 2018; Dai…

> p.5: We exclude entries that use BERT as one of their components. We use a batch size of 32 and fine-tune for 3 epochs over the data for all GLUE tasks. For each task, we selected the best fine-tuning learning rate (among 5e-5, 4e-5, 3e-5, and 2e-5) on the Dev set. Additionally, for BERTLARGE we found that finetuning was sometimes unstable on small datasets, so we ran several random restarts and selected the best model on…

**Best-matching passages in _GPT-3_** (for the reference text):
> p.10: On Winograd GPT-3 achieves 88.3%, 89.7%, and 88.6% in the zero-shot, one-shot, and few-shot settings, showing no clear in-context learning but in all cases achieving strong results just a few points below state-of-the-art and estimated human performance. We note that contamination analysis found some Winograd schemas in the training data but this appears to have only a small effect on results (see Section 4). On the…

> p.1: For all tasks, GPT-3 is applied without any gradient updates or fine-tuning, with tasks and few-shot demonstrations specified purely via text interaction with the model. GPT-3 achieves strong performance on many NLP datasets, including translation, question-answering, and cloze tasks, as well as several tasks that require on-the-fly reasoning or domain adaptation, such as unscrambling words, using a novel word in a s…

**Best-matching passages in _Training language models to follow instructions_** (for the reference text):
> p.1: (2020). These models are trained on a broad distribution of Internet data and are adaptable to a wide range of downstream tasks, but have poorly characterized behavior. Starting from these models, we then train models with three different techniques: Supervised fine-tuning (SFT). We fine-tune GPT-3 on our labeler demonstrations using supervised learning. We trained for 16 epochs, using a cosine learning rate decay, a…

> p.10: We omit GPT (prompted) from the evals on prompts submitted to GPT-3 models (left) as these prompts are already designed to perform well for GPT-3, as opposed to prompts submitted to InstructGPT models (right). 4.1 Results on the API distribution Labelers significantly prefer InstructGPT outputs over outputs from GPT-3. On our test set of prompts, our labelers significantly prefer InstructGPT outputs across model size…


---
## 12. [multihop] FlashAttention makes long contexts cheaper; does that solve the problem described in Lost in the Middle?
**Status:** `reviewed`

**Reference answer:** No. FlashAttention reduces the memory and compute cost of attention so longer contexts are feasible, but Lost in the Middle shows models use information unevenly regardless of cost, performing best when relevant information is at the start or end and worse in the middle.

**Gold papers:** FlashAttention; Lost in the Middle

- [ ] Gold papers: all needed ones listed, none unnecessary
- [ ] Every claim in the reference is supported by the papers (numbers, names, direction of findings)
- [ ] Question is unambiguous and answerable from the corpus alone
- [ ] Reference is short (1-3 sentences) and contains the key facts a grader should look for

**Best-matching passages in _FlashAttention_** (for the reference text):
> p.7: Figure 3 (left) reports the runtime in milliseconds of the forward + backward pass of FlashAttention and block-sparse FlashAttention compared to the baselines in exact, approximate, and sparse attention (exact numbers in Appendix E). Runtime grows quadratically with sequence length, but FlashAttention runs significantly faster than exact attention baselines, up to 3× faster than the PyTorch implementation. The runtim…

> p.7: Figure 3 (right) shows the memory footprint of FlashAttention and block-sparse FlashAttention compared to various exact, approximate, and sparse attention baselines. FlashAttention and block-sparse FlashAttention have the same memory footprint, which grows linearly with sequence length. FlashAttention is up to 20× more memory efficient than exact attention baselines, and is more memory-efficient than the approximate…

**Best-matching passages in _Lost in the Middle_** (for the reference text):
> p.7: Lower positions are closer to the start of the input context. Although some models show perfect accuracy on this synthetic task (e.g., Claude-1.3 and Claude-1.3 (100K)), we see again that performance is often highest when relevant information is occurs at the very start or end of the context, and rapidly degrades when models must retrieve from the middle of the input context. placed at the start of the input context,…

> p.7: However, since these models use relative positional embeddings, they can (in principle) extrapolate beyond these maximum context lengths; Shaham et al. (2023) find that both models can perform well with sequences of up to 8K tokens. Figure 8 compares the performance of decoderonly and encoder-decoder models. When Flan-UL2 is evaluated on sequences within its 2048-token training-time context window (Figure 8; left sub…
