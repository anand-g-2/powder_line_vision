"""
webapp/constants.py

Shared between app.py and calibration_routes.py -- pulled out to its own
module so the calibration blueprint can import STATIONS without a
circular import against app.py (which in turn imports and registers the
blueprint).
"""
from __future__ import annotations

STATIONS = ("station1", "station2")

# Stations kept in the code but taken out of the webapp: no tabs/cards/
# charts on the page, and their pipeline can't be started (so Station 2's
# handoff can never launch one). Remove from here to bring one back --
# the page's HTML for it would need restoring too.
DISABLED_STATIONS = ("station1",)
