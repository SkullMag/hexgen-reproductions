"""Build the separately named H2 transport control from the exact baseline bytes."""

GLOO_LAUNCH = "launch-baseline-kv-gloo.sh"


def host_staged_launcher(baseline):
    original = b'--baseline-root "$PWD"'
    if baseline.count(original) != 1 or b'--kv-transport' in baseline:
        raise ValueError("Unrecognized native baseline launcher")
    return baseline.replace(original, b'--kv-transport gloo ' + original)
