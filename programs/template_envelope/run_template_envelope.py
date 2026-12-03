"""Program: fit a smooth radial correction to the template from known particles.

Run after CTF refinement, on its refined particle CSVs. Writes
``template_envelope_correction.json`` (torch-fourier-filter's EnvelopeCorrection;
apply it to the map with ``ttsim3d-refilter``) and ``template_envelope_fit.json``.
"""

import json
import time

from picasso.managers import TemplateEnvelopeManager

#######################################
### Editable parameters for program ###
#######################################

YAML_CONFIG_PATH = "/path/to/template_envelope_example_config.yaml"


def main() -> None:
    """Fit the correction and print a summary."""
    manager = TemplateEnvelopeManager.from_yaml(YAML_CONFIG_PATH)
    start = time.time()
    result = manager.run()
    summary = {
        key: result[key]
        for key in ("particles", "z_change", "threshold_change", "net_percent")
    }
    if "held_out" in result:
        summary["held_out"] = [h["held_out"] for h in result["held_out"]["halves"]]
    print(json.dumps(summary, indent=1))
    print("wall time", time.strftime("%H:%M:%S", time.gmtime(time.time() - start)))


if __name__ == "__main__":
    main()
