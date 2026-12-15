#!/bin/bash
# Vérification avant de soumettre (1 à 3 min, sur le frontal) :   bash cluster_solveurs/verifier.sh
# Petits cas (test 1 et vérification, n = 5 / 10) avec les deux solveurs ; PETSc sur 2 processus.
# Attendu : mêmes itérations (total, L, N) et même psi_min / psi_max.
cd "$(dirname "$0")/.."
PY=${PY:-python3}
source cluster_solveurs/env_petsc.sh
mkdir -p logs
$PY -c "from mpi4py import MPI; import petsc4py; print('mpi4py et petsc4py : OK')" || { echo "PETSc absent"; exit 1; }
rm -f adaptatif/resultats/verification_*.json
for c in "test1 --n 5 --tau 0.01 --methodes LN N L1" "verif --n 10 --methodes LN N"; do
  $PY -u adaptatif/code/lancer_LN.py $c --sortie verification_ilu --solveur ilu
  $PETSC_DIR/$PETSC_ARCH/bin/mpiexec -n 2 $PY -u adaptatif/code/lancer_LN.py $c --sortie verification_petsc --solveur petsc
done
$PY - <<'PYEOF'
import json
a = json.load(open("adaptatif/resultats/verification_ilu.json"))
b = json.load(open("adaptatif/resultats/verification_petsc.json"))
cle = lambda r: (r["cas"], r["methode"], json.dumps(r["info"], sort_keys=True), r["tau"])
B = {cle(r): r for r in b}
ok = len(a) == len(b) == 5
for r in a:
    s = B[cle(r)]
    same = (r["iterations"], r["nL"], r["nN"], r["succes"]) == (s["iterations"], s["nL"], s["nN"], s["succes"])
    e = max(abs(r["psi_min"] - s["psi_min"]), abs(r["psi_max"] - s["psi_max"])) / max(abs(r["psi_min"]), 1e-30)
    ok &= same and e < 1e-6 and s["solveur_stats"]["nproc"] == 2
    print(f"{r['cas']:8s} {r['methode']:3s} ilu {r['iterations']} (L {r['nL']}/N {r['nN']})  petsc {s['iterations']} "
          f"(L {s['nL']}/N {s['nN']})  écart psi {e:.1e}  [{s['solveur_stats']['nproc']} proc., "
          f"CG {s['solveur_stats']['n_cg']}, GMRES {s['solveur_stats']['n_gmres']}, LU {s['solveur_stats']['repli_LU']}]")
print("OK : vous pouvez soumettre  sbatch cluster_solveurs/ilu.slurm  et  sbatch cluster_solveurs/petsc.slurm" if ok
      else "ECHEC : ne pas soumettre, envoyer cette sortie")
PYEOF
# Endurance : environ 1700 systèmes dans un même processus (le cas qui faisait échouer
# l'ancienne version : « Too many communicators »).
echo "Endurance (environ 1 min) ..."
if $PETSC_DIR/$PETSC_ARCH/bin/mpiexec -n 2 $PY -u adaptatif/code/lancer_LN.py test1 --n 5 --tau 0.01 --methodes LN L1 L2 MSN --sortie verification_endurance --solveur petsc > logs/verification_endurance.log 2>&1 \
   && ! grep -q -i "too many communicators\|Assertion failed\|Traceback" logs/verification_endurance.log; then
  echo "Endurance : OK ($(grep -c ' ok ' logs/verification_endurance.log) calculs, aucune erreur MPI)"
else
  echo "Endurance : ECHEC (voir logs/verification_endurance.log)"
fi
rm -f adaptatif/resultats/verification_*.json
