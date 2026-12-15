#!/bin/bash
# État des campagnes :   bash cluster_solveurs/suivi.sh
cd "$(dirname "$0")/.."
for s in ilu petsc; do
  a=$(ls adaptatif/resultats/${s}_*__[0-9]*.json 2>/dev/null | wc -l)
  b=$(ls adaptatif/resultats/${s}_*__reste*.json 2>/dev/null | wc -l)
  c=$(ls adaptatif/resultats/${s}_*__long*.json 2>/dev/null | wc -l)
  q=$(squeue -u $USER -h -o "%j" | grep -c "_$s\|LN3D_$s")
  e=$(grep -l "Traceback\|Too many communicators" logs/*${s}-*.out 2>/dev/null | wc -l)
  echo "$s : série principale $a/106, reste $b/184, long $c/1 ; $q ligne(s) en file ou en cours ; $e journal(aux) avec erreur"
done
grep -l "Traceback\|Too many communicators" logs/*.out 2>/dev/null | head -20
