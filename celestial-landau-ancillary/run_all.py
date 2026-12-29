"""Run the six checks, or a named subset, in separate Python interpreters."""
from pathlib import Path
import subprocess
import sys

CHECKS = ('chain', 'channel_sums', 'collinear', 'counts', 'tangency', 'walls')
HERE = Path(__file__).resolve().parent / 'checks'


def main(requested):
    names = requested or CHECKS
    unknown = sorted(set(names) - set(CHECKS))
    if unknown:
        print('Unknown check(s):', ', '.join(unknown), file=sys.stderr)
        print('Choose from:', ', '.join(CHECKS), file=sys.stderr)
        return 2
    paths = {name: HERE / f'check_{name}.py' for name in CHECKS}
    missing = [paths[name].name for name in names if not paths[name].is_file()]
    if missing:
        print('Missing check(s):', ', '.join(missing), file=sys.stderr)
        return 1
    failed = []
    for name in names:
        print(f'===== {name} =====', flush=True)
        result = subprocess.run([sys.executable, '-B', str(paths[name])])
        if result.returncode:
            failed.append(name)
        print(f'===== {name}: {"FAILED" if result.returncode else "passed"}\n', flush=True)
    if failed:
        print('Failed:', ', '.join(failed))
        return 1
    print('all checks passed' if set(names) == set(CHECKS) else 'selected checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
