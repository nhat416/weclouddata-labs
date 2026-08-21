#!/usr/bin/env python3
"""
Deep Shakespeare GPT - A character-level Generative Pretrained Transformer (GPT)
trained from scratch on famous Shakespearean monologues.

Highlights:
1. Performs a quick CPU vs. GPU (CUDA) benchmark to demonstrate hardware speedup.
2. Instantiates a real Transformer architecture (Self-Attention, Multi-Head Attention, MLP Blocks).
3. Generates text BEFORE training (pure gibberish).
4. Trains the network on CUDA (runs in seconds).
5. Generates text AFTER training (showing emergent Shakespearean words and style).

Usage:
    python3 deep_shakespeare_gpt.py
"""

from __future__ import annotations

import sys
import time

def check_dependencies():
    try:
        import torch
        import torch.nn as nn
        from torch.nn import functional as F
    except ImportError:
        print("Error: PyTorch is not installed in the current environment.", file=sys.stderr)
        print("Please activate your virtualenv and run: pip install torch", file=sys.stderr)
        sys.exit(1)
    return torch, nn, F

torch, nn, F = check_dependencies()

# --- Hyperparameters ---
batch_size = 64      # How many independent sequences will we process in parallel?
block_size = 64      # What is the maximum context length for predictions?
max_iters = 800      # Number of training iterations
eval_interval = 200  # Interval to evaluate loss and generate sample text
learning_rate = 1e-3
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 50
n_embd = 128         # Embedding dimension
n_head = 4           # Number of attention heads
n_layer = 4          # Number of transformer blocks (layers)
dropout = 0.1
# -----------------------

# --- Dataset: Embedded Shakespeare Monologues (~8KB of text) ---
SHAKESPEARE_TEXT = """
ROMEO:
But, soft! what light through yonder window breaks?
It is the east, and Juliet is the sun.
Arise, fair sun, and kill the envious moon,
Who is already sick and pale with grief,
That thou, her maid, art far more fair than she.
Be not her maid, since she is envious;
Her vestal livery is but sick and green
And none but fools do wear it; cast it off.
It is my lady, O, it is my love!
O, that she knew she were!
She speaks yet she says nothing: what of that?
Her eye discourses; I will answer it.
I am too bold, 'tis not to me she speaks:
Two of the fairest stars in all the heaven,
Having some business, do entreat her eyes
To twinkle in their spheres till they return.

HAMLET:
To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die—to sleep,
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to: 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep, perchance to dream—ay, there's the rub:
For in that sleep of death what dreams may come,
When we have shuffled off this mortal coil,
Must give us pause. There's the respect
That makes calamity of so long life.

PROLOGUE:
Two households, both alike in dignity,
In fair Verona, where we lay our scene,
From ancient grudge break to new mutiny,
Where civil blood makes civil hands unclean.
From forth the fatal loins of these two foes
A pair of star-cross'd lovers take their life;
Whose misadventured piteous overthrows
Do with their death bury their parents' strife.
The fearful passage of their death-mark'd love,
And the continuance of their parents' rage,
Which, but their children's end, nought could remove,
Is now the two hours' traffic of our stage;
The which if you with patient ears attend,
What here shall miss, our toil shall strive to mend.

PORTIA:
The quality of mercy is not strained.
It droppeth as the gentle rain from heaven
Upon the place beneath. It is twice blest:
It blesseth him that gives and him that takes.
'Tis mightiest in the mightiest; it becomes
The throned monarch better than his crown.
His scepter shows the force of temporal power,
The attribute to awe and majesty,
Wherein doth sit the dread and fear of kings;
But mercy is above this sceptered sway.
It is enthroned in the hearts of kings;
It is an attribute to God himself;
And earthly power doth then show likest God's
When mercy seasons justice.

JAQUES:
All the world's a stage,
And all the men and women merely players;
They have their exits and their entrances,
And one man in his time plays many parts,
His acts being seven ages. At first, the infant,
Mewling and puking in the nurse's arms.
Then the whining schoolboy, with his satchel
And shining morning face, creeping like snail
Unwillingly to school. And then the lover,
Sighing like furnace, with a woeful ballad
Made to his mistress' eyebrow. Then a soldier,
Full of strange oaths and bearded like the pard,
Jealous in honor, sudden and quick in quarrel,
Seeking the bubble reputation
Even in the cannon's mouth. And then the justice,
In fair round belly with good capon lined,
With eyes severe and beard of formal cut,
Full of wise saws and modern instances;
And so he plays his part.
"""

# Unique characters in the text
chars = sorted(list(set(SHAKESPEARE_TEXT)))
vocab_size = len(chars)
# Mapping characters to integers and vice versa
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# Convert text into a PyTorch Tensor
data = torch.tensor(encode(SHAKESPEARE_TEXT), dtype=torch.long)
n_train = int(0.9 * len(data))
train_data = data[:n_train]
val_data = data[n_train:]

# Data loading function
def get_batch(split):
    split_data = train_data if split == 'train' else val_data
    ix = torch.randint(len(split_data) - block_size, (batch_size,))
    x = torch.stack([split_data[i:i+block_size] for i in ix])
    y = torch.stack([split_data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split)
            logits, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# --- Real Transformer Model Components ---

class Head(nn.Module):
    """ One head of self-attention """
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)   # (B,T,hs)
        q = self.query(x) # (B,T,hs)
        # Compute attention score ("affinities")
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5 # (B, T, hs) @ (B, hs, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        wei = self.dropout(wei)
        # Perform the weighted aggregation of the values
        v = self.value(x) # (B,T,hs)
        out = wei @ v # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        return out

class MultiHeadAttention(nn.Module):
    """ Multiple heads of self-attention in parallel """
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    """ Simple linear layer followed by a non-linearity """
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """ Transformer block: communication followed by computation """
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Token and position embedding
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd) # Final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # Token + Position embedding
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device)) # (T,C)
        x = tok_emb + pos_emb # (B,T,C)
        x = self.blocks(x) # (B,T,C)
        x = self.ln_f(x) # (B,T,C)
        logits = self.lm_head(x) # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] # focus on last time step (B, C)
            probs = F.softmax(logits, dim=-1) # (B, C)
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

# --- Application Entrypoint ---

def main():
    print("=" * 60)
    print("      🌟 DEEP SHAKESPEARE GPT: GENERATIVE TRANSFORMER 🌟")
    print("=" * 60)
    print(f"Executing environment: {device.upper()}")
    print(f"Total vocabulary size: {vocab_size} characters")
    print(f"Dataset length:        {len(SHAKESPEARE_TEXT)} characters")
    print("-" * 60)

    # --- 1. Hardware Benchmark: CPU vs GPU ---
    if torch.cuda.is_available():
        print("⚡ Run Hardware Speed Benchmark (Large Matmul):")
        matrix_size = 3000
        print(f"Evaluating {matrix_size}x{matrix_size} matrix multiplication...")

        # CPU Benchmark
        t_cpu_start = time.time()
        a_cpu = torch.randn(matrix_size, matrix_size, device='cpu')
        b_cpu = torch.randn(matrix_size, matrix_size, device='cpu')
        _ = a_cpu @ b_cpu
        t_cpu_end = time.time()
        cpu_duration = t_cpu_end - t_cpu_start
        print(f"  🟢 CPU compute time: {cpu_duration:.4f} seconds")

        # GPU Benchmark (with warm up)
        a_gpu = torch.randn(matrix_size, matrix_size, device='cuda')
        b_gpu = torch.randn(matrix_size, matrix_size, device='cuda')
        _ = a_gpu @ b_gpu # Warmup
        torch.cuda.synchronize()

        t_gpu_start = time.time()
        _ = a_gpu @ b_gpu
        torch.cuda.synchronize()
        t_gpu_end = time.time()
        gpu_duration = t_gpu_end - t_gpu_start
        print(f"  🔥 GPU (CUDA) compute time: {gpu_duration:.4f} seconds")

        speedup = cpu_duration / max(gpu_duration, 1e-6)
        print(f"  🚀 Speedup: CUDA is {speedup:.1f}x FASTER than CPU!")
    else:
        print("⚠️ CUDA GPU is not available. Skipping benchmark...")
    print("-" * 60)

    # --- 2. Instantiate Model and Generate BEFORE Training ---
    print("🧠 Initializing GPT Language Model...")
    model = GPTLanguageModel().to(device)
    print(f"  - Embedding dimension (n_embd): {n_embd}")
    print(f"  - Self-Attention heads (n_head): {n_head}")
    print(f"  - Transformer blocks (n_layer): {n_layer}")
    print(f"  - Total trainable parameters:    {sum(p.numel() for p in model.parameters()):,}")
    print()

    print("🔴 GENERATING TEXT FROM THE UNTRAINED MODEL (EXPECT GIBBERISH):")
    print("=" * 60)
    context = torch.zeros((1, 1), dtype=torch.long, device=device) # Start with a zero token (newline)
    untrained_output = decode(model.generate(context, max_new_tokens=200)[0].tolist())
    print(untrained_output)
    print("=" * 60)
    print()

    # --- 3. Training Loop ---
    print(f"🚀 Training GPT on {device.upper()} for {max_iters} steps...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    
    t0 = time.time()
    for iteration in range(max_iters + 1):
        # Evaluate loss occasionally
        if iteration % eval_interval == 0:
            losses = estimate_loss(model)
            elapsed = time.time() - t0
            print(f"  Step {iteration:4d} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} | Elapsed: {elapsed:.2f}s")
            
        # Sample a batch of data
        xb, yb = get_batch('train')

        # Forward pass & loss evaluation
        logits, loss = model(xb, yb)
        
        # Backward pass
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    
    total_train_time = time.time() - t0
    print(f"\n🎉 Training complete in {total_train_time:.2f} seconds!")
    print("-" * 60)

    # --- 4. Generate AFTER Training ---
    print("🟢 GENERATING TEXT FROM THE TRAINED MODEL (EXPECT SHAKESPEAREAN EMERGENT SYLLABLES):")
    print("=" * 60)
    trained_output = decode(model.generate(context, max_new_tokens=300)[0].tolist())
    print(trained_output)
    print("=" * 60)

    # --- 5. Save the Trained Model ---
    model_filename = "shakespeare_gpt.pth"
    print(f"\n💾 Saving trained model weights to '{model_filename}'...")
    torch.save(model.state_dict(), model_filename)
    print("✅ Model weights successfully saved! You can load these weights later for instant text generation.")
    print("\nThanks for using Deep Shakespeare GPT!")

if __name__ == '__main__':
    main()
