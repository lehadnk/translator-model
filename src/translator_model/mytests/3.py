import torch

def sliding_average(n: list[float], k: int) -> list[float]:
    n_len = len(n)
    half = k // 2

    # префиксные суммы
    prefix = [0.0] * (n_len + 1)
    for i in range(n_len):
        prefix[i + 1] = prefix[i] + n[i]

    result = []
    for i in range(n_len):
        left = max(0, i - half)
        right = min(n_len, i + half + 1)

        window_sum = prefix[right] - prefix[left]
        window_len = right - left

        result.append(window_sum / window_len)

    return result

def sliding_average_torch(n: list[int], k: int) -> list[float]:
    n_len = len(n)
    pad_size = (k - 1) // 2
    n = torch.cat((torch.zeros(pad_size), torch.tensor(n), torch.zeros(pad_size)))
    n_strided = n.as_strided(size=(n_len, k), stride=(1, 1))
    counts = n_strided.count_nonzero(dim=1)
    return (n_strided.sum(dim=1) / counts).tolist()

def sliding_average_torch_2(n: list[int], k: int) -> list[float]:
    x = torch.tensor(n, dtype=torch.float32)
    ones = torch.ones_like(x).unsqueeze(0).unsqueeze(0) # [[[1, 1, 1, 1]]]
    counts = torch.conv1d(ones, torch.ones(1,1,k), padding=k//2) # [[[1, 1, 1]]]
    result = torch.conv1d(x.unsqueeze(0).unsqueeze(0), torch.ones(1, 1, k), padding=k//2) / counts
    return result.squeeze().squeeze().tolist()

#[0, 1, 2] -> 2
#[1, 2, 6] -> 3
#[2, 6, 4] -> 3
#[6, 4, 0] -> 2

a = [1, 2, 6, 4]
k = 3
r = sliding_average_torch(a, k)
print(r)
assert r == [1.5, 3.0, 4.0, 5.0]





#t = torch.tensor([[1, 1, 1, 1]])
#t2 = (t + 1).transpose(-1, 0)
#print(t + t2)

#A = torch.tensor([[1, 1, 0], [2, 2, 1]])
#max_col = torch.argmin(A.count_nonzero(0))
#b = torch.cat([A[:, :max_col], A[:, max_col+1:]], dim=1)
#print(b)