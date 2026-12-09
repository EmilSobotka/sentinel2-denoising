import os
import numpy as np
from common import OCM_SHADOW, ocmRead, ocmRoleMasks, readRaw


POLICY = "ocm-v1"
OCM_ONLY = "ocm-only-v1"
ROLES = ("reference", "context", "target")


def activePolicy():
    return os.environ.get("CORRNET_INPUT_POLICY", "legacy")


def enabled():
    #True if one of the OCM policies is active
    return activePolicy() in (POLICY, OCM_ONLY)


def activate(checkpoint): #set the input policy from the checkpoint
    policy = checkpoint.get("sample_cfg", {}).get("input_policy", "legacy")
    if policy not in ("legacy", POLICY, OCM_ONLY):
        raise ValueError(f"Unsupported input policy: {policy}")
    os.environ["CORRNET_INPUT_POLICY"] = policy
    return policy


def load(path, role="reference", refBuffer=6, thickBuffer=6, shadowBuffer=2): #load a single date with input policy
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role}")

    raw, scl = readRaw(path)
    ocm = ocmRead(path)
    if ocm is None or ocm.shape != scl.shape:
        raise ValueError("missing")
    if not np.isin(ocm, (0, 1, 2, 3)).all():
        raise ValueError("unknown class ocm :(")

    useSclQuality = activePolicy() != OCM_ONLY
    ref, target, _, _, _ = ocmRoleMasks(raw, scl, ocm, refBuffer, thickBuffer, shadowBuffer, useSclQuality)

    #targets use the loss mask, reference and context dates the strict one
    valid = target if role == "target" else ref
    refl = raw.copy()
    refl[:, ~valid] = np.nan
    return refl, valid, scl


def targetOk(path, crop=None, minimum=0.7, shadowMax=0.3): #enough clear and not too much shadow for a target date
    _, valid, _ = load(path, "target")
    shadow = ocmRead(path) == OCM_SHADOW
    fullOk = valid.mean() >= minimum and shadow.mean() <= shadowMax

    if crop is not None:
        valid = valid[crop]
        shadow = shadow[crop]
    return fullOk and valid.mean() >= minimum and shadow.mean() <= shadowMax
