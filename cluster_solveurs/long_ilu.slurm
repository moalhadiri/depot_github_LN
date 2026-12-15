#!/bin/bash
# Article L/N (3D), séries restantes (taches_long.txt), solveur ilu.
#   reste : Picard / Picard-Newton, maillages h = 1/64, compléments (repli, k_est, 10 pas,
#           tau intermédiaires, tolérance), solutions manufacturées, Braudeau C^1 / C^2.
#   long  : solution manufacturée n = 65 (jusqu'à 7 jours, 64 Go).
# Usage (depuis la racine du dépôt) :   sbatch cluster_solveurs/long_ilu.slurm
#SBATCH --job-name=LN3D_long_ilu
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --array=0-0
#SBATCH --output=logs/long_ilu-%a.out
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LN_SOLVEUR=ilu
PY=${PY:-python3}

K=$SLURM_ARRAY_TASK_ID
LIGNE="$(sed -n "$((K+1))p" cluster_solveurs/taches_long.txt)"
ARGS="${LIGNE/--sortie /--sortie ilu_}__long${K}"
case "$LIGNE" in *lancer_LN.py*) ARGS="$ARGS --iter_max 2000 --solveur ilu" ;; esac
echo "Tache $K (ilu) : $ARGS  -  $(hostname)  -  debut : $(date)"
$PY -u $ARGS
echo "Fin : $(date)  (code $?)"
