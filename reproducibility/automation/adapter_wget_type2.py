"""Wget Type-2 experiment from MAGIC after the canonical ordering fix."""

from adapter_wget import run_wget_profile


def run_wget_type2(context, args):
    run_wget_profile(context, args, context.spec["wget_profile"])
