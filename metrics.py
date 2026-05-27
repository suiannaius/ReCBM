import torch
import numpy as np
import sklearn.metrics


def compute_concept_metric(c_prob, c_true, mean=True):
    if isinstance(c_prob, torch.Tensor):
        c_prob = c_prob.detach().cpu().numpy()
    else:
        c_prob = np.asarray(c_prob)

    if isinstance(c_true, torch.Tensor):
        c_true = c_true.detach().cpu().numpy()
    else:
        c_true = np.asarray(c_true)

    c_pred = (c_prob >= 0.5).astype(np.int64)
    c_true = (c_true >= 0.5).astype(np.int64)

    c_acc, c_f1 = [], []
    for i in range(c_true.shape[1]):
        true_vars = c_true[:, i].reshape(-1)
        pred_vars = c_pred[:, i].reshape(-1)

        c_acc.append(sklearn.metrics.accuracy_score(true_vars, pred_vars))
        c_f1.append(sklearn.metrics.f1_score(true_vars, pred_vars, average="macro"))

    c_acc = torch.tensor(c_acc, dtype=torch.float32)
    c_f1 = torch.tensor(c_f1, dtype=torch.float32)

    if mean:
        return c_acc.mean(), c_f1.mean()
    return c_acc, c_f1


def compute_task_metric(y_prob, y_true):
    if isinstance(y_prob, torch.Tensor):
        y_pred = torch.argmax(y_prob, dim=-1).detach().cpu().numpy()
    else:
        y_pred = np.argmax(np.asarray(y_prob), axis=-1)

    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    else:
        y_true = np.asarray(y_true)

    y_pred = y_pred.astype(np.int64).reshape(-1)
    y_true = y_true.astype(np.int64).reshape(-1)

    y_acc = sklearn.metrics.accuracy_score(y_true, y_pred)
    y_f1 = sklearn.metrics.f1_score(y_true, y_pred, average="macro")
    return y_acc, y_f1


def compute_task_metric_from_pred(y_pred, y_true):
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    else:
        y_pred = np.asarray(y_pred)

    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    else:
        y_true = np.asarray(y_true)

    y_pred = y_pred.astype(np.int64).reshape(-1)
    y_true = y_true.astype(np.int64).reshape(-1)

    y_acc = sklearn.metrics.accuracy_score(y_true, y_pred)
    y_f1 = sklearn.metrics.f1_score(y_true, y_pred, average="macro", zero_division=0)
    return y_acc, y_f1


def compute_metric(c_prob, y_prob, c_true, y_true):
    c_acc, c_f1 = compute_concept_metric(c_prob, c_true)
    y_acc, y_f1 = compute_task_metric(y_prob, y_true)
    return (c_acc, c_f1), (y_acc, y_f1)