#!/bin/bash
# Article L/N (3D) : série de l'article avec le solveur GMRES + ILU (celui de l'article), 1 cœur.
# 106 calculs = séries test1-4, tau, flux, L adaptatif + vérification (test 1 de Stokke extrudé).
# Usage (depuis la racine du dépôt) :   sbatch cluster_solveurs/ilu.slurm
#SBATCH --job-name=LN3D_ilu
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-105%50
#SBATCH --output=logs/ilu-%a.out
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python3}
K=$SLURM_ARRAY_TASK_ID
ARGS="$(sed -n "$((K+1))p" cluster_solveurs/taches_solveurs.txt)"
ARGS="${ARGS/--sortie /--sortie ilu_}__${K}"
echo "Tache $K (ilu) : $ARGS  -  $(hostname)  -  debut : $(date)"
$PY -u adaptatif/code/lancer_LN.py $ARGS --iter_max 2000 --solveur ilu
echo "Fin : $(date)  (code $?)"
