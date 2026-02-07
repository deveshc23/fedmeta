"""Optionally define a custom strategy."""

from collections import OrderedDict
from logging import WARNING
from typing import Dict, List, Optional, Tuple, Union

import torch
from flwr.common import (
    EvaluateIns,
    EvaluateRes,
    FitIns,
    FitRes,
    Metrics,
    NDArrays,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.common.logger import log
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg
from flwr.server.strategy.aggregate import aggregate, weighted_loss_avg

from fedmeta.models import FemnistNetwork, StackedLSTM
from fedmeta.utils import update_ema


def fedmeta_update_meta_sgd(
    net: torch.nn.Module,
    alpha: torch.nn.ParameterList,
    beta: float,
    weights_results: NDArrays,
    gradients_aggregated: NDArrays,
    weight_decay: float,
) -> Tuple[NDArrays, torch.nn.ParameterList]:
    """Update model parameters for FedMeta(Meta-SGD)."""
    params_dict = zip(net.state_dict().keys(), weights_results)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)

    optimizer = torch.optim.Adam(
        list(net.parameters()) + list(alpha), lr=beta, weight_decay=weight_decay
    )

    for params, grad_ins, alphas in zip(net.parameters(), gradients_aggregated, alpha):
        params.grad = torch.tensor(grad_ins).to(params.dtype)
        alphas.grad = torch.tensor(grad_ins).to(params.dtype)

    optimizer.step()
    optimizer.zero_grad()
    weights_prime = [val.cpu().numpy() for _, val in net.state_dict().items()]
    return weights_prime, alpha


def fedmeta_update_maml(
    net: torch.nn.Module,
    beta: float,
    weights_results: NDArrays,
    gradients_aggregated: NDArrays,
    weight_decay: float,
) -> NDArrays:
    """Update model parameters for FedMeta(MAML)."""
    params_dict = zip(net.state_dict().keys(), weights_results)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)

    optimizer = torch.optim.Adam(list(net.parameters()), lr=beta, weight_decay=weight_decay)
    for params, grad_ins in zip(net.parameters(), gradients_aggregated):
        params.grad = torch.tensor(grad_ins).to(params.dtype)

    optimizer.step()
    optimizer.zero_grad()
    weights_prime = [val.cpu().numpy() for _, val in net.state_dict().items()]
    return weights_prime


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregate evaluation metrics with weighted average.

    Keeps 'accuracy' (personal acc) for backward compatibility/EMA,
    and adds global/personal/delta metrics if present.
    """
    total = sum(n for n, _ in metrics) or 1

    def wavg(key: str, default: float = 0.0) -> float:
        num = 0.0
        for n, m in metrics:
            if key in m:
                num += n * float(m[key])
            else:
                num += n * default
        return num / total

    # Baseline key used earlier
    acc_personal = wavg("correct")

    out: Metrics = {
        "accuracy": acc_personal,          # used by EMA block below
        "global_accuracy": wavg("global_acc", default=acc_personal),
        "personal_accuracy": wavg("personal_acc", default=acc_personal),
        "delta_acc": wavg("delta_acc", default=0.0),
        "global_loss": wavg("global_loss", default=0.0),
        "personal_loss": wavg("personal_loss", default=wavg("loss", default=0.0)),
        "delta_loss": wavg("delta_loss", default=0.0),
    }
    return out


class FedMeta(FedAvg):
    """FedMeta averages the gradient and does server parameter update through it."""

    def __init__(
        self,
        alpha: float,
        beta: float,
        data: str,
        algo: str,
        meta_epochs: int = 1,   # NEW
        adapt_epochs: int = 1,  # NEW
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.algo = algo
        self.data = data
        self.beta = beta
        self.meta_epochs = int(meta_epochs)
        self.adapt_epochs = int(adapt_epochs)

        self.ema_loss = None
        self.ema_acc = None

        if self.data == "femnist":
            self.net = FemnistNetwork()
        elif self.data == "shakespeare":
            self.net = StackedLSTM()
        else:
            raise ValueError(f"Unknown data: {self.data}")

        self.alpha = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.full_like(p, alpha)) for p in self.net.parameters()]
        )

    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager: ClientManager
    ) -> List[Tuple[ClientProxy, FitIns]]:
        """Configure the next round of training."""
        config: Dict[str, Scalar] = {
            "alpha": self.alpha,                 # type: ignore
            "algo": self.algo,
            "data": self.data,
            "meta_epochs": self.meta_epochs,
            "adapt_epochs": self.adapt_epochs,
        }
        if self.on_fit_config_fn is not None:
            # IMPORTANT: merge (do not overwrite alpha/algo/data)
            extra = self.on_fit_config_fn(server_round)
            if extra is not None:
                config.update(extra)

        fit_ins = FitIns(parameters, config)

        sample_size, min_num_clients = self.num_fit_clients(client_manager.num_available())
        clients = client_manager.sample(  # type: ignore
            num_clients=sample_size,
            min_num_clients=min_num_clients,
            server_round=server_round,
            step="fit",
        )
        return [(client, fit_ins) for client in clients]

    def configure_evaluate(
        self, server_round: int, parameters: Parameters, client_manager: ClientManager
    ) -> List[Tuple[ClientProxy, EvaluateIns]]:
        """Configure the next round of evaluation."""
        if self.fraction_evaluate == 0.0:
            return []

        config: Dict[str, Scalar] = {
            "alpha": self.alpha,                 # type: ignore
            "algo": self.algo,
            "data": self.data,
            "meta_epochs": self.meta_epochs,
            "adapt_epochs": self.adapt_epochs,
        }
        if self.on_evaluate_config_fn is not None:
            extra = self.on_evaluate_config_fn(server_round)
            if extra is not None:
                config.update(extra)

        evaluate_ins = EvaluateIns(parameters, config)

        sample_size, min_num_clients = self.num_evaluation_clients(client_manager.num_available())
        clients = client_manager.sample(  # type: ignore
            num_clients=sample_size,
            min_num_clients=min_num_clients,
            server_round=server_round,
            step="evaluate",
        )
        return [(client, evaluate_ins) for client in clients]

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Aggregate fit results using weighted average."""
        if not results:
            return None, {}
        if not self.accept_failures and failures:
            return None, {}

        weights_results: List[Tuple[NDArrays, int]] = [
            (parameters_to_ndarrays(fit_res.parameters), fit_res.num_examples)
            for _, fit_res in results
        ]

        parameters_aggregated = aggregate(weights_results)

        weight_decay_ = 0.001 if self.data == "femnist" else 0.0001

        if self.algo == "fedmeta_maml":
            grads_results: List[Tuple[NDArrays, int]] = [
                (fit_res.metrics["grads"], fit_res.num_examples)  # type: ignore
                for _, fit_res in results
            ]
            gradients_aggregated = aggregate(grads_results)
            weights_prime = fedmeta_update_maml(
                self.net,
                self.beta,
                weights_results[0][0],
                gradients_aggregated,
                weight_decay_,
            )
            parameters_aggregated = weights_prime

        elif self.algo == "fedmeta_meta_sgd":
            grads_results: List[Tuple[NDArrays, int]] = [
                (fit_res.metrics["grads"], fit_res.num_examples)  # type: ignore
                for _, fit_res in results
            ]
            gradients_aggregated = aggregate(grads_results)
            weights_prime, update_alpha = fedmeta_update_meta_sgd(
                self.net,
                self.alpha,
                self.beta,
                weights_results[0][0],
                gradients_aggregated,
                weight_decay_,
            )
            self.alpha = update_alpha
            parameters_aggregated = weights_prime

        metrics_aggregated: Dict[str, Scalar] = {}
        if self.fit_metrics_aggregation_fn:
            fit_metrics = [(res.num_examples, res.metrics) for _, res in results]
            metrics_aggregated = self.fit_metrics_aggregation_fn(fit_metrics)
        elif server_round == 1:
            log(WARNING, "No fit_metrics_aggregation_fn provided")

        return ndarrays_to_parameters(parameters_aggregated), metrics_aggregated

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures: List[Union[Tuple[ClientProxy, EvaluateRes], BaseException]],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        """Aggregate evaluation losses using weighted average."""
        if not results:
            return None, {}
        if not self.accept_failures and failures:
            return None, {}

        loss_aggregated = weighted_loss_avg(
            [(res.num_examples, res.loss) for _, res in results]
        )

        smoothing_weight = 0.95 if self.data == "femnist" else 0.7
        self.ema_loss = update_ema(self.ema_loss, loss_aggregated, smoothing_weight)
        loss_aggregated = self.ema_loss

        metrics_aggregated: Dict[str, Scalar] = {}
        if self.evaluate_metrics_aggregation_fn:
            eval_metrics = [(res.num_examples, res.metrics) for _, res in results]
            metrics_aggregated = self.evaluate_metrics_aggregation_fn(eval_metrics)

            # EMA smoothing only for the displayed "accuracy"
            if "accuracy" in metrics_aggregated:
                self.ema_acc = update_ema(
                    self.ema_acc,
                    round(float(metrics_aggregated["accuracy"] * 100), 3),
                    smoothing_weight,
                )
                metrics_aggregated["accuracy"] = self.ema_acc

        elif server_round == 1:
            log(WARNING, "No evaluate_metrics_aggregation_fn provided")

        return loss_aggregated, metrics_aggregated
