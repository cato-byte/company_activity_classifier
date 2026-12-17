"""The 21 sections of the European classification of activities (NACE Rev. 2).

The UK classification, SIC 2007, has the same sections. The first two digits of a code give the
section.
"""

SECTORS = {
    "A": "Agriculture, forestry and fishing",
    "B": "Mining and quarrying",
    "C": "Manufacturing",
    "D": "Electricity and gas",
    "E": "Water and waste",
    "F": "Construction",
    "G": "Wholesale and retail trade",
    "H": "Transport and storage",
    "I": "Hotels and restaurants",
    "J": "Information and communication",
    "K": "Finance and insurance",
    "L": "Real estate",
    "M": "Professional, scientific and technical activities",
    "N": "Administrative and support services",
    "O": "Public administration",
    "P": "Education",
    "Q": "Health and social work",
    "R": "Arts, entertainment and recreation",
    "S": "Other services",
    "T": "Households and residents' associations",
    "U": "International organisations",
}

# The last division (first two digits) of each section.
LAST_DIVISIONS = {
    "A": 3, "B": 9, "C": 33, "D": 35, "E": 39, "F": 43, "G": 47, "H": 53, "I": 56, "J": 63, "K": 66,
    "L": 68, "M": 75, "N": 82, "O": 84, "P": 85, "Q": 88, "R": 93, "S": 96, "T": 98, "U": 99,
}  # fmt: skip

# These codes say that the company does nothing, not what it does.
NO_ACTIVITY = {"74990", "99999"}  # non-trading, dormant


def find_sector(code):
    """Return the section of a code such as "56101", or None if it says nothing useful."""
    if len(code) != 5 or not code.isdigit() or code in NO_ACTIVITY:
        return None
    division = int(code[:2])
    if division == 0:
        return None
    return next(sector for sector, last in LAST_DIVISIONS.items() if division <= last)
