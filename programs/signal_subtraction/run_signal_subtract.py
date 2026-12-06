"""Program for subtracting fitted particles from their micrographs."""

import json
import time

from picasso.managers import SignalSubtractManager

#######################################
### Editable parameters for program ###
#######################################

# Edit your YAML file to configure the signal subtraction program.
YAML_CONFIG_PATH = "/path/to/signal_subtract_example_config.yaml"

################################################################
### Main function called to run the signal subtraction program ###
################################################################


def main() -> None:
    """Main function for running the signal subtraction program."""
    manager = SignalSubtractManager.from_yaml(YAML_CONFIG_PATH)
    print("Loaded configuration.")
    print("Subtracting particles...")

    start_time = time.time()
    summaries = manager.subtract_all()
    elapsed = time.strftime("%H:%M:%S", time.gmtime(time.time() - start_time))
    print(f"Signal subtraction wall time: {elapsed}")

    for name, summary in summaries.items():
        print(
            f"{name}: {summary['n_fitted']} particles fitted "
            f"({summary['n_duplicates_dropped']} duplicates dropped), "
            f"amplitude median {summary['amplitude_median']:.4g}, "
            f"own signal {summary['signal_before_median']:.2f} -> "
            f"{summary['signal_after_median']:.3f}"
        )
    print(json.dumps({"output_directory": manager.output_config.output_directory}))
    print("Done!")


if __name__ == "__main__":
    main()
