"""Build an editor proposal atomically; no machine or UI side effects."""

import math
from decimal import ROUND_HALF_UP, Decimal

from .analytical_model import CandidateResult
from .recipes import validate_parameters


def check_candidate(candidate: CandidateResult):
    check_candidate_setup(candidate)
    if candidate.sps_pressure is None:
        raise ValueError("Der ausgewählte Kandidat besitzt kein übernehmbares Ergebnis.")
    pressure_pa = candidate.sps_pressure.gauge_pa
    if not math.isfinite(pressure_pa) or not 0 <= pressure_pa <= 600000:
        raise ValueError("Skalierter SPS-Druck liegt außerhalb der SPS-Grenzen 0–6000 mbar.")


def check_candidate_setup(candidate: CandidateResult):
    if (
        candidate.status not in {"ready", "outside_model"}
        or candidate.pressure is None
        or candidate.impact is None
    ):
        raise ValueError("Der ausgewählte Kandidat besitzt kein übernehmbares Ergebnis.")
    return candidate_setup_offset(candidate)


def candidate_setup_offset(candidate: CandidateResult) -> float:
    if candidate.impact is None:
        raise ValueError("Dem Aufbau fehlen die berechneten Strahltreffer.")
    offset = candidate.impact.offset_m * 1000
    if not math.isfinite(offset) or not 0 <= offset <= 5000:
        raise ValueError("Berechneter Offset liegt außerhalb der SPS-Grenzen 0–5000 mm.")
    if candidate.mount.array_index not in range(1, 5) or candidate.mount.nozzle_index not in (1, 4):
        raise ValueError("Ungültige Array-/Düsenkombination.")
    active = candidate.impact.active_nozzles
    group = set(range(candidate.mount.nozzle_index, candidate.mount.nozzle_index + 3))
    if (
        not active
        or any(type(n) is not int for n in active)
        or len(set(active)) != len(active)
        or any(n not in group for n in active)
    ):
        raise ValueError("Keine gültige automatische Düsenwahl vorhanden.")
    return float(
        (Decimal(str(candidate.impact.offset_m)) * 1000).quantize(
            Decimal("0.1"), rounding=ROUND_HALF_UP
        )
    )


def candidate_parameters(parameters: dict, candidate: CandidateResult) -> dict:
    check_candidate(candidate)
    result = candidate_setup_parameters(parameters, candidate)
    array = result["arrays"][candidate.mount.array_index - 1]
    array["pressure_mbar"] = int(
        (Decimal(str(candidate.sps_pressure.gauge_pa)) / 100).quantize(
            Decimal("1"), rounding=ROUND_HALF_UP
        )
    )
    return validate_parameters(result)


def candidate_setup_parameters(parameters: dict, candidate: CandidateResult) -> dict:
    offset = check_candidate_setup(candidate)
    result = validate_parameters(parameters)
    if result["conveyor_speed_mm_per_sec"] <= 0:
        raise ValueError("Vor der Übernahme eine Bandgeschwindigkeit größer als 0 mm/s eintragen.")
    array = next(a for a in result["arrays"] if a["index"] == candidate.mount.array_index)
    if array["pulse_duration_ms"] != candidate.pulse_ms:
        raise ValueError("Impulsdauer wurde geändert; Berechnung erneut durchführen.")
    array["offset_mm"] = offset
    array["enabled"] = True
    array["nozzles_enabled"] = [i in candidate.impact.active_nozzles for i in range(1, 7)]
    array["conveyor_velocity_delay"] = True
    return validate_parameters(result)
