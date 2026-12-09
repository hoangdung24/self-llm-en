---
title: "Qwen3 Model Structure Explained"
description: "A walkthrough of the Qwen3 dense and MoE model structures, with the key code differences from Qwen2."
---

## Qwen3 Model Structure in Detail

![Qwen3 model structure](/images/qwen3/01-01.webp)

### Backbone network
Most of the backbone is the same as Qwen2. See this reference: [https://github.com/datawhalechina/tiny-universe/tree/main/content/Qwen-blog](https://github.com/datawhalechina/tiny-universe/tree/main/content/Qwen-blog)

### Comparison with Qwen2

Qwen3Attention adds normalization to q and k compared with Qwen2Attention. It applies RMSNorm after it computes the q and k matrices. This helps remove possible scale differences between tokens. The attention mechanism then focuses more on the relative relations between tokens, not on absolute magnitude. This improves stability and generalization. Compared with LayerNorm, this keeps the benefit of normalization and lowers the compute cost. It is a better fit for efficient models.

```python
# Qwen2Attention
query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)

# Qwen3Attention
self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
# At inference time, apply RMSNorm after the q and k matrices are computed
query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
```

## Qwen3 MoE Structure in Detail

### MoE mechanism
MoE (Mixture of Experts) is a technique that improves the generalization of a model. The idea is to split the compute task into several independent experts. Each expert handles a specific task. A gate then selects which experts process the current input. In an LLM, MoE usually replaces the MLP layer after attention.

The MLP layer is split into several experts. Each expert is a Qwen3MoeMLP instance.

```python
class Qwen3MoeMLP(nn.Module):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size if intermediate_size is not None else config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj
```

In MoeMLP, each expert has a gate_proj and an up_proj. It is not a single linear layer, unlike the MLP layer of a non-MoE model.

`Qwen3MoeSparseMoeBlock` is the module that replaces the original MLP layer. It holds several `Qwen3MoeMLP` instances. Each instance is one expert.

```python
self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
"""
Define the gate. It selects which experts process the current input.
The gate output is a tensor of shape (batch_size, seq_len, num_experts).
Each element shows which expert the input at that position should go to.
"""
self.experts = nn.ModuleList(
    [Qwen3MoeMLP(config, intermediate_size=config.moe_intermediate_size) for _ in range(self.num_experts)]
)
"""
Define the experts as a ModuleList of several Qwen3MoeMLP instances.
Each Qwen3MoeMLP instance is one expert, and it handles a specific task.
"""
```

The hidden states pass through a linear layer and go to the gate. The gate output is a tensor of shape (batch_size, seq_len, num_experts). Each element is the probability that the input at that position goes to a given expert. After every expert computes its result, the results are combined with a weighted sum to give the final output.

![MoE structure](/images/qwen3/01-02.webp)

Code walkthrough of the MoE compute process:

```python
router_logits = self.gate(hidden_states)  # Compute the logits of the selected experts
routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)  # Normalize the weights

# Loop over each expert. (Why not loop over tokens? Because there are many tokens, and each token needs several experts. So almost every expert is used. The number of experts is often smaller than the number of tokens, so this raises parallelism)
for expert_idx in range(self.num_experts):
    expert_layer = self.experts[expert_idx]
    idx, top_x = torch.where(expert_mask[expert_idx])  # Return the indices and ranks of the tokens selected for this expert

    current_state = hidden_states[None, top_x].reshape(-1, hidden_dim)
    current_hidden_states = expert_layer(current_state) * routing_weights[top_x, idx, None]

    final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states.dtype))
```

### MoeAttention improvements

### SparseMoeBlock
![Shared expert mechanism comparison](/images/qwen3/01-03.webp)

`Qwen3MoeSparseMoeBlock` removes the shared expert mechanism of `Qwen2MoeSparseMoeBlock`. This simplifies the model structure. In `Qwen2`, a shared expert network processes the input every time. This adds compute complexity and extra parameters. In `Qwen3`, the shared expert part is removed. The model only uses the experts selected by the gate. This cuts unneeded compute steps and resource use. `Qwen3` computes more efficiently. It avoids needless redundant work, which improves overall performance and speed.

Code explanation:

```python
# In Qwen2MoeSparseMoeBlock, the selected experts and the shared expert are used together; in Qwen3MoeSparseMoeBlock, only the selected experts are used
final_hidden_states = final_hidden_states + shared_expert_output
```
