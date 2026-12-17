"""LightGCN на двудольном графе лайков с BPR по наблюдаемым дизлайкам."""
import numpy as np
from scipy import sparse
import torch
from torch.nn import functional as F


def train_lightgcn(positive, negative, *, dim, layers, epochs, batch_size, seed):
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)
    n_users, n_items = positive.shape
    users, items = positive.nonzero()
    node_items = items + n_users
    edges = np.concatenate((users, node_items)), np.concatenate((node_items, users))
    adjacency = sparse.csr_matrix((np.ones(len(edges[0]), np.float32), edges),
                                  shape=(n_users + n_items,) * 2)
    degrees = np.asarray(adjacency.sum(axis=1)).ravel().clip(1)
    normalization = sparse.diags(degrees ** -0.5)
    normal = (normalization @ adjacency @ normalization).tocoo()
    graph = torch.sparse_coo_tensor(
        np.stack((normal.row, normal.col)), normal.data, normal.shape
    ).coalesce().to_sparse_csr()

    initial = torch.nn.Parameter(torch.randn(n_users + n_items, dim, generator=generator) * 0.1)
    optimizer = torch.optim.Adam([initial], lr=0.01)

    def propagate():
        embeddings = total = initial
        for _ in range(layers):
            embeddings = graph @ embeddings
            total = total + embeddings
        return total / (layers + 1)

    n_negative = np.diff(negative.indptr)
    eligible = np.flatnonzero(n_negative[users] > 0)
    if not len(eligible):
        raise ValueError("Нет пользователей с лайками и дизлайками в истории")
    losses = []
    for _ in range(epochs):
        epoch_losses = []
        order = rng.permutation(eligible)
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            u = users[batch]
            pos = node_items[batch]
            neg = n_users + negative.indices[
                negative.indptr[u] + rng.integers(n_negative[u])
            ]
            vectors = propagate()
            margin = (vectors[u] * (vectors[pos] - vectors[neg])).sum(dim=1)
            regularization = sum(initial[index].square().sum() for index in (u, pos, neg))
            loss = F.softplus(-margin).mean() + 1e-4 * regularization / len(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append((loss.item(), len(batch)))
        losses.append(sum(loss * count for loss, count in epoch_losses) / len(order))

    with torch.no_grad():
        embeddings = F.normalize(propagate()[n_users:], dim=1).numpy()
    return embeddings, losses
