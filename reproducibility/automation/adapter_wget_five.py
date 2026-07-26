"""Wget five-type experiment exactly matching the author's 1.0.6 revision."""

from adapter_wget import run_wget_profile


def run_wget_five(context, args):
    run_wget_profile(context, args, context.spec["wget_profile"])
