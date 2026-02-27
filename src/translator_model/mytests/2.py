import torch
import torch.nn as nn

#model_id = "meta-llama/Llama-3.2-1B"
#tok = AutoTokenizer.from_pretrained(model_id)
#model = AutoModel.from_pretrained(model_id)

# text = "The dog chased another dog"
# tokens = tok(text, return_tensors="pt")["input_ids"]
# embeddings = model.embed_tokens(tokens)
# hdim = embeddings.shape[-1]
vocab_size = 5
emb_dim = 16
tokens = torch.tensor([0, 1, 2, 3, 1])
embedding_layer = nn.Embedding(vocab_size, emb_dim)
embeddings = embedding_layer(tokens)
hdim = embeddings.shape[-1]

positions = torch.arange(0, 5).unsqueeze(1)
divisor = 10000 ** (torch.arange(0, emb_dim, 2) / emb_dim)
pe = torch.zeros(embeddings.shape)
pe[:,::2] = torch.sin(positions / divisor)
pe[:,1::2] = torch.cos(positions / divisor)

embeddings = (embeddings + pe).unsqueeze(0)
#embeddings = embeddings.unsqueeze(0)

W_q = nn.Linear(hdim, hdim, bias=False)
W_k = nn.Linear(hdim, hdim, bias=False)
W_v = nn.Linear(hdim, hdim, bias=False)
mha = nn.MultiheadAttention(embed_dim=hdim, num_heads=4, batch_first=True)

with torch.no_grad():
    for param in mha.parameters():
        nn.init.normal_(param, std=0.1) # Initialize weights to be non-negligible

output, _ = mha(W_q(embeddings), W_k(embeddings), W_v(embeddings))

dog1_out = output[0, 1]
dog2_out = output[0, 4]
print(dog1_out, dog2_out)
print(f"Dog output identical?: {torch.allclose(dog1_out, dog2_out, atol=1e-6)}") #True