cd ~/dz/rk
python3 exp.py --name f2_unif20k --ntr 20000 --rounds 1000 2>&1 | grep -v -i warn > logs/f2_unif20k.log
python3 exp.py --name f3_pos20k --ntr 20000 --pos 1 --rounds 1000 2>&1 | grep -v -i warn > logs/f3_pos20k.log
