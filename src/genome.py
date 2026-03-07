"""
genome.py — Module 1: Search Space & Layer-wise Genome Encoding.

Defines:
  • ObserverFactory   – maps (bit_width, calibration_technique) → observer ctor
  • get_quantizable_layers()  – introspects an nn.Module for Conv2d / Linear
  • setup_deap_toolbox()      – registers DEAP creators, operators & individual
"""

from __future__ import annotations

import random
from typing import Any

import torch
import torch.nn as nn
from torch.ao.quantization.observer import (
    HistogramObserver,
    MinMaxObserver,
    MovingAverageMinMaxObserver,
)
from deap import base, creator, tools

# ──────────────────────────────────────────────────────────────────────
# Gene constants
# ──────────────────────────────────────────────────────────────────────

BIT_WIDTH_CHOICES: list[int] = [4, 8]

CALIBRATION_TECHNIQUE_CHOICES: list[str] = [
    "MinMax",
    "MovingAverageMinMax",
    "Histogram",
]


# ──────────────────────────────────────────────────────────────────────
# Observer Mapping Factory
# ──────────────────────────────────────────────────────────────────────

class ObserverFactory:
    """
    Translates a (bit_width, calibration_technique) tuple into the
    correct ``torch.ao.quantization.observer`` constructor.

    PyTorch FX quantization expects:
      - **Activations**: unsigned ``quint8`` (range [0, 255] for 8-bit)
      - **Weights**: signed ``qint8`` with ``per_tensor_symmetric``

    For 4-bit simulation we clamp ``quant_min`` / ``quant_max``:
      - Activations: [0, 15]  (unsigned 4-bit)
      - Weights:     [-8, 7]  (signed 4-bit)
    """

    # Map technique name -> observer class
    _OBSERVER_MAP: dict[str, type] = {
        "MinMax": MinMaxObserver,
        "MovingAverageMinMax": MovingAverageMinMaxObserver,
        "Histogram": HistogramObserver,
    }

    @classmethod
    def _get_obs_cls(cls, technique: str) -> type:
        if technique not in cls._OBSERVER_MAP:
            raise ValueError(
                f"Unknown calibration technique '{technique}'. "
                f"Choose from {list(cls._OBSERVER_MAP.keys())}."
            )
        return cls._OBSERVER_MAP[technique]

    @classmethod
    def get_activation_observer(cls, bit_width: int, technique: str) -> Any:
        """
        Return observer constructor for **activations** (unsigned quint8).
        """
        if bit_width not in BIT_WIDTH_CHOICES:
            raise ValueError(f"Unsupported bit_width {bit_width}.")
        obs_cls = cls._get_obs_cls(technique)
        if bit_width == 8:
            return obs_cls.with_args(quant_min=0, quant_max=127)
        elif bit_width == 4:
            # 4-bit unsigned: [0, 15]
            return obs_cls.with_args(quant_min=0, quant_max=15)
        else:
            # 2-bit unsigned: [0, 3]
            return obs_cls.with_args(quant_min=0, quant_max=3)

    @classmethod
    def get_weight_observer(cls, bit_width: int, technique: str) -> Any:
        """
        Return observer constructor for **weights** (signed qint8, symmetric).
        """
        if bit_width not in BIT_WIDTH_CHOICES:
            raise ValueError(f"Unsupported bit_width {bit_width}.")
        obs_cls = cls._get_obs_cls(technique)
        if bit_width == 8:
            return obs_cls.with_args(
                dtype=torch.qint8,
                qscheme=torch.per_tensor_symmetric,
            )
        elif bit_width == 4:
            # 4-bit signed symmetric: [-8, 7]
            return obs_cls.with_args(
                dtype=torch.qint8,
                qscheme=torch.per_tensor_symmetric,
                quant_min=-8,
                quant_max=7,
            )
        else:
            # 2-bit signed symmetric: [-2, 1]
            return obs_cls.with_args(
                dtype=torch.qint8,
                qscheme=torch.per_tensor_symmetric,
                quant_min=-2,
                quant_max=1,
            )

    @classmethod
    def get_observer(cls, bit_width: int, technique: str) -> Any:
        """Backward-compatible alias — returns the activation observer."""
        return cls.get_activation_observer(bit_width, technique)


# ──────────────────────────────────────────────────────────────────────
# Layer Introspection
# ──────────────────────────────────────────────────────────────────────

def get_quantizable_layers(
    model: nn.Module,
) -> list[tuple[str, str]]:
    """
    Walk the model and return a list of ``(layer_name, layer_type_str)``
    for every ``Conv2d`` and ``Linear`` module.

    Example return value::

        [("conv1", "Conv2d"), ("conv2", "Conv2d"), ("fc1", "Linear")]
    """
    layers: list[tuple[str, str]] = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            layers.append((name, type(module).__name__))
    return layers


# ──────────────────────────────────────────────────────────────────────
# DEAP Toolbox Setup
# ──────────────────────────────────────────────────────────────────────

def _random_gene() -> tuple[int, str]:
    """Generate one random gene: (bit_width, calibration_technique)."""
    # Bias defaults heavily to 4-bit to help satisfy the max 2 8-bit layer constraint
    bw = random.choices([4, 8], weights=[0.8, 0.2], k=1)[0]
    tech = random.choice(CALIBRATION_TECHNIQUE_CHOICES)
    return (bw, tech)


def setup_deap_toolbox(num_layers: int) -> base.Toolbox:
    """
    Configure and return a DEAP ``Toolbox`` for the multi-objective
    quantization search.

    Chromosome layout
    -----------------
    Each individual is a ``list`` of length ``num_layers``.  Every element
    is a ``(bit_width, calibration_technique)`` tuple (a "gene").

    Fitness
    -------
    We minimise three objectives simultaneously::

        (-1.0, -1.0, -1.0)  →  accuracy_loss, model_size, latency

    Operators
    ---------
    - ``cxTwoPoint``           : two-point crossover (works on lists of any type)
    - ``mutate``: custom per-gene uniform mutation (see ``mutate_gene``)
    - ``select``: ``selNSGA2`` from DEAP (initial selection; we later integrate
      Pymoo for crowding-distance refinement)
    """

    # -- Fitness & Individual types (only create once) --
    if not hasattr(creator, "FitnessMulti"):
        creator.create(
            "FitnessMulti",
            base.Fitness,
            weights=(-1.0, -1.0, -1.0),
        )
    if not hasattr(creator, "Individual"):
        creator.create("Individual", list, fitness=creator.FitnessMulti)

    toolbox = base.Toolbox()

    # Gene & individual generators
    toolbox.register("gene", _random_gene)
    toolbox.register(
        "individual",
        tools.initRepeat,
        creator.Individual,
        toolbox.gene,
        n=num_layers,
    )
    toolbox.register(
        "population",
        tools.initRepeat,
        list,
        toolbox.individual,
    )

    # Genetic operators
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register(
        "mutate",
        mutate_gene,
        bit_choices=BIT_WIDTH_CHOICES,
        technique_choices=CALIBRATION_TECHNIQUE_CHOICES,
        indpb=0.3,           # per-gene mutation probability
    )
    toolbox.register("select", tools.selNSGA2)

    return toolbox


def mutate_gene(
    individual: list,
    bit_choices: list[int],
    technique_choices: list[str],
    indpb: float = 0.3,
) -> tuple[list]:
    """
    Custom per-gene uniform mutation for tuple-valued genes.

    For each gene in the individual, with probability ``indpb``:
      • Re-roll the bit_width   (uniform from ``bit_choices``)
      • Re-roll the technique   (uniform from ``technique_choices``)

    Returns the mutated individual wrapped in a 1-tuple (DEAP convention).
    """
    for i in range(len(individual)):
        if random.random() < indpb:
            new_bw = random.choices([4, 8], weights=[0.8, 0.2], k=1)[0]
            new_tech = random.choice(technique_choices)
            individual[i] = (new_bw, new_tech)
    return (individual,)
