import numpy as np
import random
import torch
import torch.nn.functional as F


def select_all(clients, n):
    num_clients = len(clients)
    selected_count = min(n, num_clients)
    return random.sample(range(num_clients), selected_count)


def select_top_10_by_loss(selected_clients, client_losses):
    if len(selected_clients) <= 10:
        return selected_clients
    client_loss_pairs = list(zip(selected_clients, client_losses))
    sorted_pairs = sorted(client_loss_pairs, key=lambda x: x[1], reverse=True)
    top_10 = [pair[0] for pair in sorted_pairs[:10]]
    return top_10


def _flatten_gradients(gradients):
    """Flattens a list of gradient tensors into a single 1D tensor."""
    flat_grads = []
    for grad_tensor in gradients:
        if grad_tensor is not None:
            flat_grads.append(grad_tensor.reshape(-1))
    if not flat_grads:
        return torch.tensor([])
    return torch.cat(flat_grads)


def fedcsgs(client_ids, client_gradients):
    """
    Selects the top 10 clients based on the cosine similarity of their gradients
    to the global average gradient.
    """
    if not client_ids or not client_gradients:
        return []

    # Flatten gradients for each client
    flat_gradients = {cid: _flatten_gradients(client_gradients[cid]) for cid in client_ids if cid in client_gradients}

    # Filter out clients with no gradients
    valid_client_ids = [cid for cid in client_ids if cid in flat_gradients and flat_gradients[cid].numel() > 0]
    if not valid_client_ids:
        return []

    # Calculate the global average gradient
    # Ensure all tensors are on the same device and stack them
    # Use a list comprehension to ensure order and filter missing gradients
    stacked_gradients = torch.stack([flat_gradients[cid] for cid in valid_client_ids])
    global_gradient = torch.mean(stacked_gradients, dim=0)

    # Calculate cosine similarity for each client
    similarities = []
    for cid in valid_client_ids:
        client_grad = flat_gradients[cid]
        # Use unsqueeze to make them broadcastable for cosine_similarity
        similarity = F.cosine_similarity(client_grad.unsqueeze(0), global_gradient.unsqueeze(0))
        similarities.append((cid, similarity.item()))

    # Sort clients by similarity in descending order
    similarities.sort(key=lambda x: x[1], reverse=True)

    # Select the top 10 clients
    top_10_clients = [cid for cid, sim in similarities[:10]]

    return top_10_clients
