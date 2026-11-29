#!/usr/bin/env bash
# usage: bc.sh <tag> <extras> [splits...]  builds caches (retries on transient GPU OOM from other jobs)
cd ~/dz/rk
tag=$1; ex=$2; shift 2
run() { for i in 1 2 3 4 5 6; do python3 build_cache.py "$@" && return 0; echo RETRY "$@"; sleep 20; done; }
for s in "$@"; do
  case $s in
    tune) run $tag $ex tune 100000 110000;;
    val) run $tag $ex val 0 10000;;
    test) run $tag $ex test;;
    train) run $tag $ex train 10000 100000 100 0.2;;
    trainfull) run $tag $ex trainfull 10000 30000 600 1.0;;
  esac
done
