cd ~/dz/rk
python3 exp.py --name f1_full20k --split trainfull --ntr 20000 --k1 600 --frac 1 --rounds 1000 2>&1 | grep -v -i warn > logs/f1_full20k.log
