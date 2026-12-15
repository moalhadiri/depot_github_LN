#!/bin/bash
# Article L/N (3D) : mêmes 106 calculs, solveur PETSc parallèle (4 processus MPI,
# CG pour les systèmes symétriques, GMRES pour Newton, préconditionneur BoomerAMG).
# Usage (depuis la racine du dépôt) :   sbatch cluster_solveurs/petsc.slurm
#SBATCH --job-name=LN3D_petsc
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-105%50
#SBATCH --output=logs/petsc-%a.out
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python3}
source cluster_solveurs/env_petsc.sh
NP=${NP:-4}
K=$SLURM_ARRAY_TASK_ID
ARGS="$(sed -n "$((K+1))p" cluster_solveurs/taches_solveurs.txt)"
ARGS="${ARGS/--sortie /--sortie petsc_}__${K}"
echo "Tache $K (petsc, $NP processus) : $ARGS  -  $(hostname)  -  debut : $(date)"
$PETSC_DIR/$PETSC_ARCH/bin/mpiexec -n $NP $PY -u adaptatif/code/lancer_LN.py $ARGS --iter_max 2000 --solveur petsc
echo "Fin : $(date)  (code $?)"
