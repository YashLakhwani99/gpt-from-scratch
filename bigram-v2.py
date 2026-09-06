import os

import torch
import torch.nn as nn
from torch.nn import functional as F
import pandas as pd
import urllib
from tqdm import tqdm
from torchview import draw_graph
from torchinfo import summary


# hyperparameters
batch_size = 64 # how many independent sequences will we process in parallel?
block_size = 256 # what is the maximum context length for predictions?
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
eval_iters = 200
n_embd=384
n_head=6
n_layer=6
dropout=0.2
# ------------

torch.manual_seed(1337)

if os.path.exists("cars.txt"):
    with open("cars.txt", "r", encoding="utf-8") as f:
        text = f.read()

else:
    # Download the car reviews dataset
    url = "https://huggingface.co/datasets/florentgbelidji/car-reviews/resolve/main/train_car.csv"
    urllib.request.urlretrieve(url, "train_car.csv")

    # Read the dataset
    df = pd.read_csv("train_car.csv")

    # Create a plain-text corpus
    with open("cars.txt", "w", encoding="utf-8") as f:
        for review in df["Review"].dropna():
            f.write(review + "\n")

    # Read the corpus
    with open("cars.txt", "r", encoding="utf-8") as f:
        text = f.read()


print(f"Dataset contains {len(text):,} characters")

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)
# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# Train and test splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data)) # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


class Head(nn.Module):
    """one head of the self-attention"""

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)   # (B,T,C)
        q = self.query(x) # (B,T,C)
        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) * C**-0.5 # (B,T,C) @ (B,C,T) ---> (B,T,T)
        wei = wei.masked_fill(self.tril[:T,:T] == 0, float('-inf')) # (B,T,T)
        wei = F.softmax(wei, dim=-1) # (B,T,T)
        wei = self.dropout(wei)
        # perform the weighted aggregation of the values
        v = self.value(x) # (B,T,C)
        out = wei @ v # (B,T,T) @ (B,T,C) ---> (B,T,C)
        return out


class MultiHeadAttention(nn.Module):
    """multiple heads of self-attention in parallel"""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])  
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)  
        out = self.dropout(self.proj(out))
        return out

class FeedFoward(nn.Module):
    """a simple linear layer followed by a non-linearity"""

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd , n_embd * 4),
            nn.ReLU(),
            nn.Linear(n_embd * 4, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """a single transformer block"""

    def __init__(self, n_embd, num_head):
        # n_embd: embedding dimension, num_heads: the number of heads we'd like
        super().__init__()
        head_size = n_embd // num_head
        self.sa = MultiHeadAttention(num_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.layerNorm1 = nn.LayerNorm(n_embd)
        self.layerNorm2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.layerNorm1(x))
        x = x + self.ffwd(self.layerNorm2(x))
        return x

# super simple bigram model
class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd=n_embd, num_head=n_head) for _ in range(n_layer)])
        self.layerNorm = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)        

    def forward(self, idx, targets=None):

        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        token_embd = self.token_embedding_table(idx) # (B,T,C)
        position_embd = self.position_embedding_table(torch.arange(T, device=device)) # (T, C)
        x = token_embd + position_embd        
        x = self.blocks(x) # (B,T,C)
        x = self.layerNorm(x)
        logits = self.lm_head(x) # (B, T, vocab_size)n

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
            idx_condition = idx[:, -block_size:] # crop context to the last block_size tokens
            # get the predictions
            logits, loss = self(idx_condition)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

model = BigramLanguageModel()
m = model.to(device)


# ============================================================
# ADDED: MODEL ARCHITECTURE VISUALIZATION
# ============================================================

print("\n" + "=" * 80)
print("MODEL ARCHITECTURE")
print("=" * 80)

# Get a real batch so torchview sees the actual input type.
example_x, example_y = get_batch('train')

model_graph = draw_graph(
    m,
    input_data=example_x,
    device=device,
    graph_name="CarGPT",
    depth=6,
    expand_nested=True,
    show_shapes=True,
)

model_graph.visual_graph.render(
    "car_gpt_architecture",
    format="png",
    cleanup=True
)

print("Architecture graph saved to: car_gpt_architecture.png")


# ============================================================
# ADDED: MODEL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("MODEL SUMMARY")
print("=" * 80)

summary(
    m,
    input_data=example_x,
    depth=6,
    col_names=[
        "input_size",
        "output_size",
        "num_params",
        "trainable",
    ],
)


# ============================================================
# ORIGINAL CODE CONTINUES
# ============================================================

# create a PyTorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)


# ============================================================
# ADDED: TRAINING LOADER
# ============================================================

print("\n" + "=" * 80)
print("TRAINING")
print("=" * 80)

progress_bar = tqdm(
    range(max_iters),
    desc="Training",
    unit="step",
    dynamic_ncols=True,
    bar_format=(
        "{l_bar}{bar}| "
        "{n_fmt}/{total_fmt} "
        "[{elapsed}<{remaining}, {rate_fmt}] "
        "{postfix}"
    )
)

for iter in progress_bar:

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        losses = estimate_loss()

        progress_bar.set_postfix(
            train_loss=f"{losses['train']:.4f}",
            val_loss=f"{losses['val']:.4f}"
        )

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


# generate from the model
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))