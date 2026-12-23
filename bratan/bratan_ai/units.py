"""Measurements in the units that Settings asks for.

Home Assistant shows each measurement in the unit of its unit system, or in the one chosen for
that sensor, so one home can mix °C with °F. The agent is told all of them alike.
"""

from dataclasses import dataclass, replace

CELSIUS, FAHRENHEIT = "°C", "°F"
CUBIC_FOOT, GALLON, POUND = 0.028316846592, 0.003785411784, 0.45359237  # In m³, m³ and kg.
# How large each unit is, among the units of the same quantity. The numbers are definitions.
SIZES = (
    {"mm": 0.001, "cm": 0.01, "m": 1, "km": 1000,
     "in": 0.0254, "ft": 0.3048, "yd": 0.9144, "mi": 1609.344, "nmi": 1852},
    {"mm²": 0.000001, "cm²": 0.0001, "m²": 1, "km²": 1_000_000, "ha": 10_000,
     "in²": 0.00064516, "ft²": 0.09290304, "yd²": 0.83612736, "ac": 4046.8564224,
     "mi²": 2_589_988.110336},
    {"mL": 0.000001, "L": 0.001, "m³": 1, "fl. oz.": GALLON / 128, "gal": GALLON,
     "ft³": CUBIC_FOOT, "CCF": CUBIC_FOOT * 100, "MCF": CUBIC_FOOT * 1000},
    {"mL/s": 0.0036, "L/s": 3.6, "L/min": 0.06, "L/h": 0.001, "m³/s": 3600, "m³/min": 60,
     "m³/h": 1, "ft³/min": CUBIC_FOOT * 60, "gal/min": GALLON * 60, "gal/h": GALLON,
     "gal/d": GALLON / 24},
    {"g": 0.001, "kg": 1, "oz": POUND / 16, "lb": POUND, "st": POUND * 14},
    {"Pa": 1, "hPa": 100, "mbar": 100, "kPa": 1000, "cbar": 1000, "bar": 100_000,
     "mmHg": 133.322387415, "inHg": 3386.388640341, "inH₂O": 249.0889083333348,
     "psi": 6894.757293168361},
    {"mm/s": 0.0036, "m/min": 0.06, "m/s": 3.6, "km/h": 1,
     "in/s": 0.09144, "ft/s": 1.09728, "mph": 1.609344},
    {"mm/d": 1, "mm/h": 24, "in/d": 25.4, "in/h": 609.6},
)
# What a unit of the other system becomes, as in Home Assistant's own unit systems, and weights
# as well. A unit that is in neither, such as % or W, stays.
SYSTEMS = {
    "metric": {
        "in": "mm", "ft": "m", "yd": "m", "mi": "km", "nmi": "km",
        "in²": "cm²", "ft²": "m²", "yd²": "m²", "ac": "ha", "mi²": "km²",
        "fl. oz.": "mL", "gal": "L", "ft³": "m³", "CCF": "m³", "MCF": "m³",
        "ft³/min": "m³/min", "gal/min": "L/min", "gal/h": "L/h", "gal/d": "L/h",
        "oz": "g", "lb": "kg", "st": "kg", "inHg": "hPa", "inH₂O": "kPa", "psi": "kPa",
        "in/s": "mm/s", "ft/s": "km/h", "mph": "km/h", "in/d": "mm/d", "in/h": "mm/h",
    },
    "us": {
        "mm": "in", "cm": "in", "m": "ft", "km": "mi",
        "mm²": "in²", "cm²": "in²", "m²": "ft²", "ha": "ac", "km²": "mi²",
        "mL": "fl. oz.", "L": "gal", "m³": "ft³",
        "mL/s": "gal/min", "L/s": "gal/min", "L/min": "gal/min", "L/h": "gal/h",
        "m³/s": "ft³/min", "m³/min": "ft³/min", "m³/h": "ft³/min",
        "g": "oz", "kg": "lb", "mmHg": "inHg", "Pa": "psi", "hPa": "psi", "mbar": "psi",
        "kPa": "psi", "cbar": "psi", "bar": "psi",
        "mm/s": "in/s", "m/min": "in/s", "m/s": "mph", "km/h": "mph", "mm/d": "in/d",
        "mm/h": "in/h",
    },
}


@dataclass(frozen=True)
class Units:
    """Settings → Location and units. "home" leaves a measurement as Home Assistant shows it."""

    temperature: str = "home"  # Or °C or °F.
    system: str = "home"  # Or one of SYSTEMS.
    # Home Assistant's own unit system, for what names no unit or comes from elsewhere.
    home_temperature: str = CELSIUS
    home_system: str = "metric"

    @property
    def chosen(self) -> bool:
        """Whether the agent may be told other numbers than Home Assistant shows."""
        return (self.temperature, self.system) != ("home", "home")

    def told(self, unit: str | None, device_class: str = "") -> str | None:
        """The unit in which a measurement is told. Without a device class, as in Home Assistant,
        letters such as "m" or "st" may mean anything, so only degrees change."""
        if unit in (CELSIUS, FAHRENHEIT):
            return unit if self.temperature == "home" else self.temperature
        to = SYSTEMS.get(self.system, {}).get(unit, unit) if device_class else unit
        return "inHg" if to == "psi" != unit and device_class == "atmospheric_pressure" else to

    def elsewhere(self) -> Units:
        """The same for what Home Assistant did not measure, such as the weather."""
        return replace(
            self,
            temperature=self.home_temperature if self.temperature == "home" else self.temperature,
            system=self.home_system if self.system == "home" else self.system)


def convert(value: float, unit: str, to: str, device_class: str = "") -> float:
    """A measurement in another unit of the same quantity, to a tenth of a degree or to as many
    digits as it had, and at least four."""
    if unit == to:
        return value
    if to in (CELSIUS, FAHRENHEIT):
        zero = 0 if device_class == "temperature_delta" else 32
        return round((value - zero) / 1.8 if to == CELSIUS else value * 1.8 + zero, 1)
    sizes = next(sizes for sizes in SIZES if unit in sizes)
    digits = sum(character.isdigit() for character in str(value).lstrip("-0."))
    return float(f"{value * sizes[unit] / sizes[to]:.{min(max(digits, 4), 12)}g}")


def whole(value: float) -> float:
    """The same number, without a fraction of nothing."""
    return int(value) if value == int(value) else value


def convert_shown(value: float, unit: str, to: str) -> float:
    """A temperature that a thermostat shows, in another unit. In a home with °F, Home Assistant
    shows it in whole degrees: a device that is set to 22 °C, not to 22.2, shows 72 °F."""
    if unit == to:
        return value
    result = convert(value, unit, to)
    return whole(round(result * 2) / 2 if to == CELSIUS and value == int(value) else result)


def in_unit(state: str, unit: str | None, to: str | None, device_class: str = "") -> str:
    """A state in another unit; one that is no number stays."""
    if unit == to:
        return state
    try:
        number = convert(float(state), unit, to, device_class)
    except ValueError:
        return state
    return str(int(number)) if number.is_integer() else str(number)
