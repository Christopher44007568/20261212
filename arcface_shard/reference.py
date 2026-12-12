"""Independent full-vocabulary reference, including a Decimal slow path."""

from __future__ import annotations

import array
import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Any, Sequence

from .model import ArcFaceConfig


PI_TEXT = (
    "3.141592653589793238462643383279502884197169399375105820974944592307"
    "8164062862089986280348253421170679821480865132823066470938446"
)


def _decimal_sin(value: Decimal) -> Decimal:
    pi = Decimal(PI_TEXT)
    two_pi = 2 * pi
    value %= two_pi
    if value > pi:
        value -= two_pi
    if value > pi / 2:
        value = pi - value
    elif value < -pi / 2:
        value = -pi - value
    term = value
    total = value
    square = value * value
    for index in range(1, 80):
        term = -term * square / Decimal((2 * index) * (2 * index + 1))
        total += term
        if abs(term) < Decimal("1e-78"):
            break
    return total


def _decimal_cos(value: Decimal) -> Decimal:
    return _decimal_sin(value + Decimal(PI_TEXT) / 2)


def _decimal_acos(value: Decimal) -> Decimal:
    if value >= 1:
        return Decimal(0)
    if value <= -1:
        return Decimal(PI_TEXT)
    theta = Decimal(str(math.acos(float(value))))
    for _ in range(8):
        delta = (_decimal_cos(theta) - value) / (-_decimal_sin(theta))
        theta -= delta
        if abs(delta) < Decimal("1e-70"):
            break
    return theta


@dataclass(frozen=True, slots=True)
class ReferenceOutput:
    target_angles: array.array
    target_cosines: array.array
    target_margin_cosines: array.array
    target_logits: array.array
    sample_losses: array.array
    loss: float
    loss_sum: float
    grad_embeddings: array.array
    grad_weights: array.array
    grad_target_cosines: array.array


def _flatten(values: Sequence[Any]) -> array.array:
    if hasattr(values, "detach"):
        values = values.detach().cpu().tolist()
    elif hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, array.array):
        result = array.array("d")
        result.frombytes(values.tobytes())
        return result
    if not values:
        return array.array("d")
    first = values[0]
    if isinstance(first, (list, tuple, array.array)):
        result = array.array("d")
        for row in values:
            result.extend(float(value) for value in row)
        return result
    return array.array("d", (float(value) for value in values))


def _float_reference(
    embeddings: array.array,
    labels: Sequence[int],
    weights: array.array,
    classes: int,
    dim: int,
    config: ArcFaceConfig,
) -> ReferenceOutput:
    samples = len(labels)
    target_angles = array.array("d", [0.0]) * samples
    target_cosines = array.array("d", [0.0]) * samples
    target_margin_cosines = array.array("d", [0.0]) * samples
    target_logits = array.array("d", [0.0]) * samples
    sample_losses = array.array("d", [0.0]) * samples
    grad_embeddings = array.array("d", [0.0]) * (samples * dim)
    grad_weights = array.array("d", [0.0]) * (classes * dim)
    grad_target_cosines = array.array("d", [0.0]) * samples
    scaled_grad = 1.0 / samples if config.reduction == "mean" and samples else 1.0

    weight_norms = []
    for class_id in range(classes):
        row = weights[class_id * dim : (class_id + 1) * dim]
        norm = math.sqrt(math.fsum(value * value for value in row))
        if not norm > 0.0 or not math.isfinite(norm):
            raise ValueError(f"class {class_id} has zero or invalid L2 norm")
        weight_norms.append(norm)
    cos_m = math.cos(config.margin)
    sin_m = math.sin(config.margin)
    loss_values: list[float] = []

    for sample in range(samples):
        target = int(labels[sample])
        if target < 0 or target >= classes:
            raise ValueError(f"label {target} outside 0..{classes - 1}")
        x = embeddings[sample * dim : (sample + 1) * dim]
        x_norm = math.sqrt(math.fsum(value * value for value in x))
        if not x_norm > 0.0 or not math.isfinite(x_norm):
            raise ValueError(f"embedding {sample} has zero or invalid L2 norm")
        inv_x = 1.0 / x_norm if config.normalize else 1.0
        cosines: list[float] = []
        logits: list[float] = []
        for class_id in range(classes):
            row = weights[class_id * dim : (class_id + 1) * dim]
            inv_w = 1.0 / weight_norms[class_id] if config.normalize else 1.0
            cosine = math.fsum(
                x[index] * row[index] for index in range(dim)
            ) * inv_x * inv_w
            cosines.append(cosine)
            if class_id != target:
                logits.append(config.scale * cosine)
                continue
            z = min(max(cosine, -1.0 + config.eps), 1.0 - config.eps)
            angle = math.acos(z)
            sine = math.sqrt(max(0.0, 1.0 - z * z))
            if config.easy_margin and angle + config.margin > math.pi:
                margin_cosine = z
                derivative = 1.0
            else:
                margin_cosine = z * cos_m - sine * sin_m
                derivative = (cos_m * sine + z * sin_m) / sine
            target_angles[sample] = angle
            target_cosines[sample] = z
            target_margin_cosines[sample] = margin_cosine
            target_logits[sample] = config.scale * margin_cosine
            grad_target_cosines[sample] = derivative
            logits.append(config.scale * margin_cosine)

        maximum = max(logits)
        total = math.fsum(math.exp(value - maximum) for value in logits)
        lse = maximum + math.log(total)
        loss = lse - target_logits[sample]
        sample_losses[sample] = loss
        loss_values.append(loss)
        gradient_hat = [0.0] * dim
        for class_id in range(classes):
            probability = math.exp(logits[class_id] - lse)
            coefficient = probability - (1.0 if class_id == target else 0.0)
            if class_id == target:
                coefficient *= grad_target_cosines[sample]
            coefficient *= config.scale
            row = weights[class_id * dim : (class_id + 1) * dim]
            inv_w = 1.0 / weight_norms[class_id] if config.normalize else 1.0
            for index in range(dim):
                gradient_hat[index] += coefficient * row[index] * inv_w
                grad_weights[class_id * dim + index] += (
                    coefficient * x[index] * inv_x
                )
        if config.normalize:
            projection = math.fsum(
                gradient_hat[index] * x[index] * inv_x for index in range(dim)
            )
            for index in range(dim):
                gradient_hat[index] = (
                    inv_x * gradient_hat[index]
                    - x[index] * inv_x * inv_x * projection
                )
        for index in range(dim):
            grad_embeddings[sample * dim + index] = gradient_hat[index] * scaled_grad

    for class_id in range(classes):
        row = weights[class_id * dim : (class_id + 1) * dim]
        inv_w = 1.0 / weight_norms[class_id] if config.normalize else 1.0
        offset = class_id * dim
        projection = math.fsum(
            grad_weights[offset + index] * row[index] * inv_w
            for index in range(dim)
        )
        for index in range(dim):
            if config.normalize:
                grad_weights[offset + index] = inv_w * (
                    grad_weights[offset + index]
                    - row[index] * inv_w * projection
                )
            grad_weights[offset + index] *= scaled_grad
    for sample in range(samples):
        geometric = grad_target_cosines[sample]
        grad_target_cosines[sample] = (
            (math.exp(-sample_losses[sample]) - 1.0)
            * config.scale
            * geometric
            * scaled_grad
        )
    loss_sum = math.fsum(loss_values)
    loss = loss_sum / samples if config.reduction == "mean" and samples else loss_sum
    return ReferenceOutput(
        target_angles,
        target_cosines,
        target_margin_cosines,
        target_logits,
        sample_losses,
        loss,
        loss_sum,
        grad_embeddings,
        grad_weights,
        grad_target_cosines,
    )


def _decimal_reference(
    embeddings: array.array,
    labels: Sequence[int],
    weights: array.array,
    classes: int,
    dim: int,
    config: ArcFaceConfig,
    precision: int,
) -> ReferenceOutput:
    with localcontext() as context:
        context.prec = max(50, precision)
        samples = len(labels)
        D = Decimal
        scale = D.from_float(config.scale)
        margin = D.from_float(config.margin)
        eps = D.from_float(config.eps)
        cos_m = _decimal_cos(margin)
        sin_m = _decimal_sin(margin)
        pi = D(PI_TEXT)
        x_values = [
            [D.from_float(value) for value in embeddings[sample * dim : (sample + 1) * dim]]
            for sample in range(samples)
        ]
        w_values = [
            [D.from_float(value) for value in weights[class_id * dim : (class_id + 1) * dim]]
            for class_id in range(classes)
        ]
        weight_norms = [sum(value * value for value in row).sqrt() for row in w_values]
        grad_weights = [[D(0) for _ in range(dim)] for _ in range(classes)]
        target_angles = array.array("d", [0.0]) * samples
        target_cosines = array.array("d", [0.0]) * samples
        target_margin_cosines = array.array("d", [0.0]) * samples
        target_logits = array.array("d", [0.0]) * samples
        sample_losses = array.array("d", [0.0]) * samples
        grad_embeddings = array.array("d", [0.0]) * (samples * dim)
        grad_target_cosines = array.array("d", [0.0]) * samples
        losses: list[Decimal] = []
        scaled_grad = D(1) / D(samples) if config.reduction == "mean" and samples else D(1)

        for sample in range(samples):
            target = int(labels[sample])
            if target < 0 or target >= classes:
                raise ValueError(f"label {target} outside 0..{classes - 1}")
            x = x_values[sample]
            x_norm = sum(value * value for value in x).sqrt()
            inv_x = D(1) / x_norm if config.normalize else D(1)
            cosines: list[Decimal] = []
            logits: list[Decimal] = []
            target_values: tuple[Decimal, Decimal, Decimal, Decimal, Decimal] | None = None
            for class_id in range(classes):
                row = w_values[class_id]
                inv_w = D(1) / weight_norms[class_id] if config.normalize else D(1)
                cosine = sum(x[index] * row[index] for index in range(dim)) * inv_x * inv_w
                cosines.append(cosine)
                if class_id != target:
                    logits.append(scale * cosine)
                    continue
                z = min(max(cosine, -1 + eps), 1 - eps)
                angle = _decimal_acos(z)
                sine = max(D(0), 1 - z * z).sqrt()
                if config.easy_margin and angle + margin > pi:
                    margin_cosine = z
                    derivative = D(1)
                else:
                    margin_cosine = z * cos_m - sine * sin_m
                    derivative = (cos_m * sine + z * sin_m) / sine
                target_values = (angle, z, margin_cosine, derivative, scale * margin_cosine)
                logits.append(scale * margin_cosine)
            assert target_values is not None
            angle, z, margin_cosine, derivative, target_logit = target_values
            maximum = max(logits)
            total = sum((value - maximum).exp() for value in logits)
            lse = maximum + total.ln()
            loss = lse - target_logit
            losses.append(loss)
            target_angles[sample] = float(angle)
            target_cosines[sample] = float(z)
            target_margin_cosines[sample] = float(margin_cosine)
            target_logits[sample] = float(target_logit)
            sample_losses[sample] = float(loss)
            grad_target_cosines[sample] = float(derivative)
            gradient_hat = [D(0) for _ in range(dim)]
            for class_id in range(classes):
                probability = (logits[class_id] - lse).exp()
                coefficient = probability - (D(1) if class_id == target else D(0))
                if class_id == target:
                    coefficient *= derivative
                coefficient *= scale
                row = w_values[class_id]
                inv_w = D(1) / weight_norms[class_id] if config.normalize else D(1)
                for index in range(dim):
                    gradient_hat[index] += coefficient * row[index] * inv_w
                    grad_weights[class_id][index] += coefficient * x[index] * inv_x
            if config.normalize:
                projection = sum(gradient_hat[index] * x[index] * inv_x for index in range(dim))
                for index in range(dim):
                    gradient_hat[index] = (
                        inv_x * gradient_hat[index]
                        - x[index] * inv_x * inv_x * projection
                    )
            for index in range(dim):
                grad_embeddings[sample * dim + index] = float(
                    gradient_hat[index] * scaled_grad
                )

        flat_grad_weights = array.array("d", [0.0]) * (classes * dim)
        for class_id in range(classes):
            row = w_values[class_id]
            inv_w = D(1) / weight_norms[class_id] if config.normalize else D(1)
            projection = sum(
                grad_weights[class_id][index] * row[index] * inv_w
                for index in range(dim)
            )
            for index in range(dim):
                value = grad_weights[class_id][index]
                if config.normalize:
                    value = inv_w * (
                        value - row[index] * inv_w * projection
                    )
                flat_grad_weights[class_id * dim + index] = float(
                    value * scaled_grad
                )
        loss_sum = float(sum(losses))
        for sample in range(samples):
            grad_target_cosines[sample] *= (
                (math.exp(-sample_losses[sample]) - 1.0)
                * config.scale
                / samples
                if config.reduction == "mean" and samples
                else (math.exp(-sample_losses[sample]) - 1.0) * config.scale
            )
        loss = loss_sum / samples if config.reduction == "mean" and samples else loss_sum
        return ReferenceOutput(
            target_angles,
            target_cosines,
            target_margin_cosines,
            target_logits,
            sample_losses,
            loss,
            loss_sum,
            grad_embeddings,
            flat_grad_weights,
            grad_target_cosines,
        )


def full_vocab_reference(
    embeddings: Sequence[Any],
    labels: Sequence[int],
    weights: Sequence[Any],
    *,
    num_classes: int | None = None,
    dim: int | None = None,
    config: ArcFaceConfig | None = None,
    scale: float | None = None,
    margin: float | None = None,
    eps: float | None = None,
    normalize: bool | None = None,
    reduction: str | None = None,
    easy_margin: bool | None = None,
    high_precision: bool = False,
    precision: int = 80,
) -> ReferenceOutput:
    """Compute the exact dense-vocabulary objective as an independent oracle."""

    base = config or ArcFaceConfig()
    overrides = {
        key: value
        for key, value in {
            "scale": scale,
            "margin": margin,
            "eps": eps,
            "normalize": normalize,
            "reduction": reduction,
            "easy_margin": easy_margin,
        }.items()
        if value is not None
    }
    if overrides:
        from dataclasses import replace

        base = replace(base, **overrides)
    flat_embeddings = _flatten(embeddings)
    flat_weights = _flatten(weights)
    if hasattr(labels, "detach"):
        labels = labels.detach().cpu().tolist()
    elif hasattr(labels, "tolist"):
        labels = labels.tolist()
    target_labels = [int(value) for value in labels]
    if dim is None:
        if num_classes is None or not target_labels:
            raise ValueError("dim is required when it cannot be inferred")
        dim = len(flat_weights) // int(num_classes)
    dim = int(dim)
    if dim <= 0:
        raise ValueError("dim must be positive")
    if num_classes is None:
        if len(flat_weights) % dim:
            raise ValueError("weight matrix is not divisible by dim")
        num_classes = len(flat_weights) // dim
    classes = int(num_classes)
    if classes <= 0:
        raise ValueError("num_classes must be positive")
    if len(flat_weights) != classes * dim:
        raise ValueError("weight matrix shape does not match num_classes x dim")
    if len(flat_embeddings) != len(target_labels) * dim:
        raise ValueError("embedding matrix shape does not match samples x dim")
    if high_precision:
        return _decimal_reference(
            flat_embeddings, target_labels, flat_weights, classes, dim, base, precision
        )
    return _float_reference(
        flat_embeddings, target_labels, flat_weights, classes, dim, base
    )


reference_arcface = full_vocab_reference
