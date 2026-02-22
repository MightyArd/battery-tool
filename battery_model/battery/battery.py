from dataclasses import dataclass


@dataclass(frozen=True)
class BatteryConfig:
    name: str
    usable_kwh: float
    max_charge_kw: float
    max_discharge_kw: float
    roundtrip_efficiency: float
