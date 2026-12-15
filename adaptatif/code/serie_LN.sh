#!/bin/bash
# Séries de l'article L/N (chaque ligne < 20 min sur un portable ; plus
# gros maillages : voir serie_LN.slurm).
cd "$(dirname "$0")/../.."
P=adaptatif/code/lancer_LN.py
python3 -u $P test1 --n 5 9 17 33 --tau 0.01 --methodes LN N L1 L2 MSN --M 1
python3 -u $P test2 --n 5 9 17 33 --tau 0.01 --methodes LN N L1 L2 MSN --M 1
python3 -u $P test1 --n 17 --tau 0.001 0.1 1 --methodes LN N L1 L2 MSN --M 1 --sortie test1_tau
python3 -u $P test3 --n 12.5 6.25 --methodes LN N L1 L2 MSN --M 1e-5
python3 -u $P test4 --n 17 --methodes LN N L1 L2 MSN --M 1
python3 -u $P test4 --n 17 --methodes LN --flux --sortie test4_flux
python3 -u $P test2 --n 17 33 --tau 0.01 --methodes LN MSN --variante code --sortie code_stokke
python3 -u $P test1 --n 17 --tau 1 --methodes Ladapt L1 L2 --sortie Ladapt
