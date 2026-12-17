# Calcul déporté sur le PC fixe

Le Mac garde l'édition, LaTeX, les tests et les petits cas ; les gros calculs
partent sur le PC fixe (« LaTour » : Windows 11 + WSL2 Ubuntu 26.04,
Ryzen 5 5500 6 cœurs / 12 threads, RTX 5070 12 Go, 16 Go de RAM dont 12 Go
pour WSL via .wslconfig). Synchronisation par rsync sur SSH, pas par MEGA.

Accès : alias `fixe` de `~/.ssh/config` (réseau local). Les
scripts neutralisent son `RemoteCommand`/`RequestTTY` et passent par
`wsl.exe -d Ubuntu`.

## Utilisation

```bash
# une fois (et après modification de environment-fixe.yml)
dev/remote/remote_setup.sh

# lancer : pousse tensap/ + dev/, exécute dans tmux sur le fixe
cd dev/general_domain/poisson
../../remote/remote_run.sh -n bpx15 -- python bpx_solve.py --m 15
#   -> affiche l'ID, ex. 20261121-143012-bpx15

dev/remote/remote_status.sh                 # liste des runs, charge, GPU
dev/remote/remote_status.sh ID 50           # fin du log
dev/remote/remote_status.sh -k ID           # tuer
dev/remote/remote_pull.sh ID                # rapatrier ce que le run a écrit
dev/remote/remote_pull.sh -w ID             # attendre la fin puis rapatrier
```

Côté fixe : code dans `~/work/tensap`, un dossier par run dans
`~/work/runs/ID` (`job.sh`, `meta.txt`, `log.txt`, `exit_code`).
Env conda `tensap-fixe` (`environment-fixe.yml`, versions exactes dans
`environment-fixe.lock.txt`). Par défaut `OMP_NUM_THREADS=6` (`-t N` pour
changer) : sous Linux un seul runtime OpenMP, pas le blocage du Mac.

## Règles de synchronisation

- **Push** (`rsync --update`) : n'écrase jamais un fichier plus récent sur le
  fixe ; rien n'est supprimé là-bas.
- **Pull** : seuls les fichiers créés/modifiés depuis le lancement du run
  reviennent. Si le fichier local a changé sur le Mac entre-temps (un `.jsonl`
  complété localement, par exemple), il n'est pas écrasé : la version du fixe
  est posée à côté en `NOM.fixe.EXT`, à fusionner à la main.
- Éviter de lancer en même temps sur le Mac et le fixe un script qui ajoute au
  même `.jsonl`.

## Mode serveur (configuré le 21/11/2026)

WSL2 arrête Ubuntu quelques secondes après la fermeture du dernier `wsl.exe`,
ce qui tuerait tmux dès la fin de la session SSH (et un processus lancé depuis
SSH meurt avec elle). D'où, côté Windows :

- tâche planifiée **WSL-keepalive** : au démarrage du PC, sans session ouverte
  (type S4U, « exécuter même si l'utilisateur n'est pas connecté »), elle garde
  `wsl.exe -d Ubuntu --exec sleep 2147483647` ouvert ; redémarrée si elle meurt ;
- veille et hibernation sur secteur : jamais (`powercfg /change standby-timeout-ac 0`) ;
- `%UserProfile%\.wslconfig` : `memory=12GB`, `swap=8GB`.

Le PC peut donc rester sur l'écran de connexion Windows (session fermée), y
compris après un redémarrage de Windows Update. `remote_run.sh` vérifie le
keepalive et le relance (`schtasks /run`) avant chaque run ; il passe en mode
attaché (`-a`) seulement si la relance échoue. Constaté le 21/11 : fermer la
session Windows arrête WSL et le keepalive, la relance suivante suffit, puis
tout tourne session fermée (GPU compris).

Pour recréer la tâche (PowerShell administrateur) :

```powershell
$a = New-ScheduledTaskAction -Execute "wsl.exe" -Argument "-d Ubuntu --exec sleep 2147483647"
$t = New-ScheduledTaskTrigger -AtStartup
$p = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType S4U -RunLevel Limited
$s = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -Hidden
Register-ScheduledTask -TaskName "WSL-keepalive" -Action $a -Trigger $t -Principal $p -Settings $s -Force
```
