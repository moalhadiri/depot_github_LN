#!/bin/bash
# Environnement PETSc + MPICH (PETSC_DIR et PETSC_ARCH à adapter à votre installation).
#   source cluster_solveurs/env_petsc.sh
export PETSC_DIR="${PETSC_DIR:-$HOME/petsc}"
export PETSC_ARCH="${PETSC_ARCH:-arch-opt}"
if [ -d "$PETSC_DIR/$PETSC_ARCH/bin" ]; then
  export PATH="$PETSC_DIR/$PETSC_ARCH/bin:$PATH"
  export LD_LIBRARY_PATH="$PETSC_DIR/$PETSC_ARCH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
