from base import *
import argparse
parser=argparse.ArgumentParser(description="V55 on a new 8-bit drawing. Uses two complete V53D passes.")
parser.add_argument('input',type=Path);parser.add_argument('output',type=Path)
args=parser.parse_args();dst=args.output.resolve();src=args.input.resolve()
assert src.is_file()
dst.mkdir(exist_ok=False,parents=True)
run(dst,src)
from merge55 import merge
from select_local import recover
merge(dst,dst/'base.svg',dst/'r1.svg')
recover(dst)
from lines55 import lines
lines(dst)
from arcs import review
review(dst);print('Output',dst/'v55.svg')
