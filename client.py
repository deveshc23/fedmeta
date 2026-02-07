"""Define your client class and a function to construct such clients."""

from collections import OrderedDict
from typing import Callable, Dict, List, Tuple
import numpy as np
import flwr as fl
import torch
import torch.nn
from flwr.common.typing import NDArrays, Scalar
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from fedmeta.models import test, test_meta, train, train_meta


@torch.no_grad()
def _eval_no_adapt(
    net: torch.nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[float, float]:
    """Evaluate WITHOUT adaptation on the given loader."""
    criterion = torch.nn.CrossEntropyLoss()
    net.eval()
    total_loss, correct, total = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = net(x)
        total_loss += criterion(out, y).item() * y.size(0)
        pred = out.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)

    if total == 0:
        raise ValueError("Loader has 0 samples, exiting...")
    return total_loss / total, correct / total


class FlowerClient(fl.client.NumPyClient):
    """Standard Flower client for Local training."""

    def __init__(
        self,
        net: torch.nn.Module,
        trainloaders: Dict[str, List[DataLoader]],
        valloaders: Dict[str, List[DataLoader]],
        cid: str,
        device: torch.device,
        num_epochs: int,
        learning_rate: float,
        gradient_step: int,
    ):
        self.net = net
        self.trainloaders = trainloaders
        self.valloaders = valloaders
        self.cid = int(cid)
        self.device = device
        self.num_epochs = int(num_epochs)
        self.learning_rate = float(learning_rate)
        self.gradient_step = int(gradient_step)

    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        return [val.cpu().numpy() for _, val in self.net.state_dict().items()]

    def set_parameters(self, parameters: NDArrays) -> None:
        params_dict = zip(self.net.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.Tensor(v) for k, v in params_dict})
        self.net.load_state_dict(state_dict, strict=True)

    def fit(  # type: ignore
        self, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Tuple[NDArrays, int, Dict]:
        self.set_parameters(parameters)
        algo = str(config["algo"])

        total_len = len(self.trainloaders["qry"][self.cid].dataset) + len(
            self.trainloaders["sup"][self.cid].dataset
        )

        # Allow overriding local epochs from server config (optional, minimal)
        local_epochs = int(config.get("local_epochs", self.num_epochs))

        if algo in ("fedavg", "fedavg_meta"):
            loss = train(
                self.net,
                self.trainloaders["sup"][self.cid],
                self.device,
                epochs=local_epochs,
                learning_rate=self.learning_rate,
            )
            return self.get_parameters({}), total_len, {"loss": float(loss), "local_epochs": local_epochs}

        if algo in ("fedmeta_maml", "fedmeta_meta_sgd"):
            alpha = config["alpha"]
            meta_epochs = int(config.get("meta_epochs", 1))

            loss, grads = train_meta(  # type: ignore
                self.net,
                self.trainloaders["sup"][self.cid],
                self.trainloaders["qry"][self.cid],
                alpha,
                self.device,
                self.gradient_step,
                meta_epochs=meta_epochs,
            )

            # lightweight diagnostics (safe)
            grad_norm = float(np.sqrt(sum((g ** 2).sum() for g in grads))) if grads is not None else 0.0

            return self.get_parameters({}), total_len, {
                "loss": float(loss),
                "meta_epochs": meta_epochs,
                "grad_norm": grad_norm,
                "sup_n": len(self.trainloaders["sup"][self.cid].dataset),
                "qry_n": len(self.trainloaders["qry"][self.cid].dataset),
                "grads": grads,
            }

        raise ValueError("Unsupported algorithm")

    def evaluate(  # type: ignore
        self, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Tuple[float, int, Dict]:
        self.set_parameters(parameters)
        algo = str(config["algo"])
        data = str(config["data"])

        total_len = len(self.valloaders["qry"][self.cid].dataset) + len(
            self.valloaders["sup"][self.cid].dataset
        )

        sup_loader = self.valloaders["sup"][self.cid]
        qry_loader = self.valloaders["qry"][self.cid]

        # --- global (no adaptation) ---
        global_loss, global_acc = _eval_no_adapt(self.net, qry_loader, self.device)

        # --- personalized (with adaptation depending on algo) ---
        if algo == "fedavg":
            personal_loss, personal_acc = global_loss, global_acc

        elif algo == "fedavg_meta":
            adapt_epochs = int(config.get("adapt_epochs", 1))
            personal_loss, personal_acc = test(
                self.net,
                sup_loader,
                qry_loader,
                self.device,
                algo=algo,
                data=data,
                learning_rate=self.learning_rate,
                adapt_epochs=adapt_epochs,
            )

        elif algo in ("fedmeta_maml", "fedmeta_meta_sgd"):
            alpha = config["alpha"]
            personal_loss, personal_acc = test_meta(
                self.net,
                sup_loader,
                qry_loader,
                alpha,
                self.device,
                self.gradient_step,
            )

        else:
            raise ValueError("Unsupported algorithm")

        delta_acc = float(personal_acc - global_acc)
        delta_loss = float(personal_loss - global_loss)

        # Keep "correct" for backward compatibility with your existing weighted_average()
        return float(personal_loss), total_len, {
            "correct": float(personal_acc),
            "loss": float(personal_loss),

            # NEW analysis keys
            "global_acc": float(global_acc),
            "global_loss": float(global_loss),
            "personal_acc": float(personal_acc),
            "personal_loss": float(personal_loss),
            "delta_acc": float(delta_acc),
            "delta_loss": float(delta_loss),
            "sup_n": len(sup_loader.dataset),
            "qry_n": len(qry_loader.dataset),
        }


def gen_client_fn(
    num_epochs: int,
    trainloaders: Dict[str, List[DataLoader]],
    valloaders: Dict[str, List[DataLoader]],
    learning_rate: float,
    model: DictConfig,
    gradient_step: int,
) -> Callable[[str], FlowerClient]:
    """Generate the client function that creates the Flower Clients."""

    def client_fn(cid: str) -> FlowerClient:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        net = instantiate(model).to(device)

        return FlowerClient(
            net,
            trainloaders,
            valloaders,
            cid,
            device,
            num_epochs,
            learning_rate,
            gradient_step,
        )

    return client_fn
