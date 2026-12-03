"""Run ordinary annotation, or opt in to a failure-only v5.5 progress prompt."""
import sys

import generate


def main():
    if '--failed-progress-prompt' in sys.argv[1:]:
        from failed_progress import main as repair
        repair()
    else:
        if '--help' in sys.argv or '-h' in sys.argv:
            print('For an existing canonical v5.5 run, use --failed-progress-prompt --help for repair options.')
        generate.main()


if __name__ == '__main__':
    main()
