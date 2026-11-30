import sys

from uncali_eval.run import main

if __name__ == "__main__":   # cần guard: worker 'spawn' import lại module chính
    sys.exit(main())
