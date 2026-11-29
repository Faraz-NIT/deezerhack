#!/usr/bin/env bash
# usage: q.sh <queue-file>  : runs each line as "python3 exp.py <line>" sequentially (one retry on failure, e.g. transient GPU OOM)
cd ~/dz/rk
while IFS= read -r line; do
  [ -z "$line" ] && continue
  name=$(echo "$line" | sed -E 's/.*--name ([^ ]+).*/\1/')
  python3 exp.py $line > logs/$name.log 2>&1 || { sleep 30; python3 exp.py $line > logs/$name.log 2>&1; }
done < "$1"
