"""Final corrected all-node-type Wget experiment from MAGIC 1.0.6."""

from adapter_wget import run_wget_profile


def run_wget_all(context, args):
    run_wget_profile(context, args, context.spec["wget_profile"])
