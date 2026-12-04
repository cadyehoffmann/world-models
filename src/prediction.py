
import torch


@torch.inference_mode()
def predict_next(
    rnn,
    z,
    action,
    hidden,
    temperature=1.0,
    method="stochastic"
):

    if method == "stochastic":

        return rnn.sample_next(
            z,
            action,
            hidden,
            temperature=temperature
        )

    logits, means, log_stds, next_hidden = rnn(
        z.unsqueeze(1),
        action.unsqueeze(1),
        hidden
    )

    logits = logits[:, -1]
    means = means[:, -1]

    if method == "component_mean":

        indices = logits.argmax(
            dim=-1,
            keepdim=True
        )

        z_next = torch.gather(
            means,
            dim=-1,
            index=indices
        ).squeeze(-1)

    elif method == "mixture_mean":

        probabilities = torch.softmax(
            logits / temperature,
            dim=-1
        )

        z_next = (
            probabilities * means
        ).sum(dim=-1)

    else:

        raise ValueError(
            f"Unknown prediction method: {method}"
        )

    return z_next, next_hidden
