"""Bind a CPU child before importing numerical libraries."""

import argparse
import os


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cpus', default='')
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command and a.command[0] == '--' else a.command
    if not command:
        raise ValueError('Missing child command')
    if a.cpus:
        cpus = {int(x) for x in a.cpus.split(',')}
        if not cpus <= os.sched_getaffinity(0):
            raise ValueError('Requested CPUs not in current affinity')
        os.sched_setaffinity(0, cpus)
    os.execvpe(command[0], command, os.environ.copy())


if __name__ == '__main__':
    main()
