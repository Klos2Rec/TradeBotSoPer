# Scanner d'actions gratuit (Europe / USA / Asie)

Un scanner boursier **100 % gratuit** et automatisé qui analyse chaque jour (et chaque semaine) les actions des grands indices mondiaux, détecte des configurations de **pullback dans une tendance haussière avec figure de retournement**, envoie une **alerte Telegram avec graphique annoté** et publie un **rapport HTML sur GitHub Pages**.

Il fonctionne sans serveur à payer grâce à **GitHub Actions** (sur un dépôt public) et récupère les cours sur **Yahoo Finance** (avec solution de secours **Stooq**).

> **Avertissement important** : cet outil est fourni à titre purement informatif et éducatif. **Il ne constitue en aucun cas un conseil en investissement**, ni une incitation à acheter ou vendre un titre financier. Vous êtes seul responsable de vos décisions de trading et d'investissement.

---

## Ce que fait le scanner

À chaque exécution (clôture Asie, Europe, USA, puis synthèse hebdomadaire le samedi) :

1. **Charge la liste des actions** des indices activés dans `config.yaml` (CAC 40, SBF 120, DAX 40, Euro Stoxx 50, FTSE 100, AEX, S&P 500, Nasdaq 100, Nikkei 225, Hang Seng), mise en cache dans `data/universe/`.
2. **Télécharge l'historique des cours** (journalier `1d` ou hebdomadaire `1wk`).
3. **Évalue chaque action** selon les critères techniques ci-dessous et calcule un **score sur 100**.
4. Pour les candidats retenus, vérifie la **tendance hebdomadaire** (en journalier) et récupère les **prochains événements** (publications de résultats, ex-dividende).
5. **Génère un graphique** (chandeliers, MM30/50/200, volume, RSI, niveaux clés, figure détectée, stop/objectif et dates de résultats sur la frise future) dans `docs/charts/`.
6. **Envoie une alerte Telegram** (en évitant les doublons grâce au délai de carence enregistré dans `state/signals.json`).
7. **Met à jour le rapport web** `docs/index.html`, consultable directement via GitHub Pages.

---

## Tableau des critères d'analyse

Tous les seuils, poids et le caractère obligatoire (`required`) sont réglables dans [`config.yaml`](config.yaml).

| Critère | Clé `config.yaml` | Obligatoire par défaut | Poids | Description |
| :--- | :--- | :---: | :---: | :--- |
| **Ordre des moyennes mobiles** | `trend_ma_order` | Oui | 20 | Tendance haussière établie : `MM200 < MM50 < MM30` |
| **Zone de RSI (14)** | `rsi_range` | Oui | 15 | RSI(14) compris entre `30` et `50` (respiration / pullback sans surachat) |
| **Croisement Momentum (10)** | `momentum_cross` | Oui | 15 | `Close - Close[10]` est repassé au-dessus de `0` il y a `<= 3` bougies |
| **Liquidité** | `liquidity` | Oui | 10 | Montant échangé moyen quotidien suffisant (ex. >= 2 M€ Europe/Asie, 10 M$ USA) |
| **Absence de divergence** | `no_divergence` | Oui | 10 | Ni divergence haussière ni divergence baissière Prix/RSI sur les 60 dernières bougies |
| **Figure de retournement** | `reversal_pattern` | Oui | 15 | Figure chartiste (double/triple creux, ETE inversée, biseau descendant, creux arrondi) ou chandelier de retournement (marteau, avalement, étoile du matin, pénétrante), **terminée** ou **en formation** |
| **Confirmation des volumes** | `volume_confirmation` | Non (bonus) | 10 | Volume >= `1,2×` la moyenne (`1d`) ou `1,0×` (`1wk`) depuis le croisement du momentum |
| **Tendance hebdomadaire** | `weekly_trend` | Non (bonus) | 5 | En scan journalier : clôture hebdo > MM30 hebdo et MM30 > MM50 |
| **Régime de marché** | `market_regime` | Non (info) | 0 | Indice de référence de la région > sa MM200 (ajoute un avertissement si faux) |

Un signal est retenu si **tous les critères obligatoires sont validés** et si le **score >= `min_score`** (`60/100` par défaut). Un avertissement est ajouté si une publication de résultats a lieu dans les `5` prochains jours (`earnings_warning_days`).

---

## Guide d'installation pas à pas (100 % gratuit, sans serveur)

### Étape 1 — Installer Git sur Windows (une seule fois)

1. Téléchargez **Git for Windows** sur [git-scm.com/download/win](https://git-scm.com/download/win).
2. Lancez l'installateur et cliquez sur *Next* jusqu'à la fin (les options par défaut conviennent).
3. Vérifiez l'installation en ouvrant le terminal Windows (*PowerShell*) et en tapant :
   ```powershell
   git --version
   ```

### Étape 2 — Créer un dépôt GitHub **public**

> **Pourquoi public ?** Sur GitHub, les dépôts **publics** bénéficient gratuitement de **GitHub Actions illimité** et de **GitHub Pages**. Vos clés Telegram resteront totalement privées dans les *Secrets* GitHub.

1. Créez un compte gratuit sur [github.com](https://github.com) si ce n'est pas déjà fait.
2. Cliquez sur **+** (en haut à droite) → **New repository**.
3. Donnez un nom (ex. `stock-scanner`), choisissez **Public**, ne cochez pas *Add a README*, puis cliquez sur **Create repository**.

### Étape 3 — Envoyer les fichiers sur GitHub

Ouvrez *PowerShell* dans le dossier du projet (`IA_Plugin_Saxo`) et exécutez (en remplaçant `VOTRE_PSEUDO` et `stock-scanner`) :

```powershell
git init
git branch -M main
git add .
git commit -m "Installation initiale du scanner"
git remote add origin https://github.com/VOTRE_PSEUDO/stock-scanner.git
git push -u origin main
```

*(Alternative sans Git en ligne de commande : sur la page de votre dépôt vide, cliquez sur **uploading an existing file** et glissez-déposez les fichiers — attention à bien inclure le dossier caché `.github/workflows/`.)*

### Étape 4 — Créer votre bot Telegram avec `@BotFather`

1. Ouvrez l'application **Telegram** (téléphone ou ordinateur).
2. Cherchez **`@BotFather`** (avec la coche bleue vérifiée) et démarrez la discussion.
3. Envoyez la commande : `/newbot`
4. Choisissez un nom affiché (ex. `Mon Scanner Actions`), puis un nom d'utilisateur finissant par `bot` (ex. `mon_scanner_actions_bot`).
5. `@BotFather` vous donne un **token** ressemblant à :
   `1234567890:AAHxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx`
   **Gardez-le précieusement et ne le partagez jamais.**

### Étape 5 — Récupérer votre `TELEGRAM_CHAT_ID`

1. Dans Telegram, recherchez votre nouveau bot (par son `@nom_bot`), ouvrez la conversation et cliquez sur **Démarrer** (ou envoyez-lui `bonjour`).
2. Ouvrez dans votre navigateur l'adresse suivante en remplaçant `<TOKEN>` par votre token :
   ```
   https://api.telegram.org/bot<TOKEN>/getUpdates
   ```
3. Dans le texte JSON affiché, repérez `"chat":{"id":123456789,...}`.
   Le nombre `123456789` est votre **`TELEGRAM_CHAT_ID`**.
   *(Si le résultat est `{"ok":true,"result":[]}`, renvoyez un message à votre bot et rafraîchissez la page.)*

### Étape 6 — Ajouter les 2 secrets dans GitHub

1. Sur votre dépôt GitHub, allez dans **Settings** (Paramètres) → menu de gauche **Secrets and variables** → **Actions**.
2. Cliquez sur **New repository secret** et créez :
   - Name : `TELEGRAM_BOT_TOKEN` → Secret : votre token `@BotFather`
   - Name : `TELEGRAM_CHAT_ID` → Secret : votre identifiant numérique de chat

### Étape 7 — Activer GitHub Actions et GitHub Pages

1. **GitHub Actions** : cliquez sur l'onglet **Actions** de votre dépôt. Si un bouton vert *I understand my workflows, go ahead and enable them* apparaît, cliquez dessus.
2. Vérifiez aussi **Settings** → **Actions** → **General** → section *Workflow permissions* : assurez-vous que **Read and write permissions** est bien autorisé (le workflow le demande déjà via `permissions: contents: write`).
3. **GitHub Pages** (rapport HTML) :
   - Allez dans **Settings** → **Pages**.
   - Dans **Build and deployment / Source**, choisissez **Deploy from a branch**.
   - Sélectionnez la branche **`main`** et le dossier **`/docs`**, puis cliquez sur **Save**.
   - Après le premier scan, votre rapport sera accessible à l'adresse :
     `https://VOTRE_PSEUDO.github.io/stock-scanner/`

### Étape 8 — Lancer un premier scan manuel (PC ou application mobile GitHub)

1. Allez dans l'onglet **Actions** → sélectionnez **Scanner d'actions** dans la colonne de gauche.
2. Cliquez sur **Run workflow** (bouton déroulant à droite).
3. Choisissez par exemple :
   - `region` : `europe`
   - `timeframe` : `1d`
   - `tickers` : laissez vide (ou mettez `AIR.PA,MC.PA,AAPL` pour un test rapide en 30 secondes)
   - `dry_run` : `false` (ou `true` pour tester sans envoyer sur Telegram)
4. Cliquez sur **Run workflow**.

> **Astuce mobile** : vous pouvez aussi lancer un scan à la demande depuis l'application officielle **GitHub Mobile** (iOS / Android) : ouvrez votre dépôt → **Actions** → **Scanner d'actions** → **Run workflow**.

---

## Horaires automatiques

Les scans tournent automatiquement via `.github/workflows/scan.yml` :

| Scan | Cron (UTC) | Heure de Paris (hiver / été) | Périmètre |
| :--- | :---: | :---: | :--- |
| **Asie journalier** | `0 9 * * 1-5` | 10h00 / 11h00 (lun–ven) | Nikkei 225, Hang Seng (`1d`) |
| **Europe journalier** | `15 17 * * 1-5` | 18h15 / 19h15 (lun–ven) | CAC 40, SBF 120, DAX 40, Euro Stoxx 50, FTSE 100, AEX (`1d`) |
| **USA journalier** | `45 21 * * 1-5` | 22h45 / 23h45 (lun–ven) | S&P 500, Nasdaq 100 (`1d`) |
| **Hebdomadaire** | `0 8 * * 6` | 09h00 / 10h00 (samedi) | Toutes les régions (`1wk`) |

Chaque exécution enregistre l'état et le rapport dans le dépôt, ce qui évite aussi la désactivation automatique des crons GitHub après 60 jours d'inactivité.

---

## Personnaliser `config.yaml`

Vous pouvez modifier [`config.yaml`](config.yaml) directement depuis l'interface web de GitHub (icône crayon ✏️ → *Commit changes*) :

- **Activer / désactiver un indice** : passez `enabled: true` ou `enabled: false` sous `indices:`.
- **Ajouter vos propres actions** : listez leurs tickers Yahoo sous `extra_tickers:` (par exemple `europe: ["STLAP.PA", "TTE.PA"]`).
- **Ajuster les seuils** : modifiez `rsi_range` (`min`/`max`), `momentum_cross` (`max_bars_since_cross`), `min_score`, ou passez un critère en `required: false` pour le transformer en simple bonus.
- **Délai entre deux alertes sur une même action** : `dedup.cooldown_days` (`10` jours en journalier, `28` jours en hebdomadaire par défaut).
- **Recevoir un message même s'il n'y a aucun signal** : passez `telegram.send_empty_summary: true`.

---

## Limites connues

- **Yahoo Finance est une source non officielle** : il peut ponctuellement limiter les requêtes ou manquer une date de résultats. Le scanner télécharge par lots avec pauses/retries et bascule automatiquement sur **Stooq** en secours pour les cours manquants.
- **Retards des tâches planifiées GitHub Actions** : aux heures de pointe (notamment autour de `00:00` ou `xx:00` UTC), GitHub peut démarrer un cron avec 5 à 30 minutes de retard.
- **Délai des données** : les scans sont planifiés après la clôture de chaque marché, mais les cotations gratuites peuvent avoir un léger décalage.

---

## Exécution locale sur Windows (optionnel)

Si vous souhaitez exécuter ou tester le scanner sur votre PC :

1. Installez **Python 3.11** depuis [python.org/downloads](https://www.python.org/downloads/) en cochant **Add python.exe to PATH**.
2. Dans *PowerShell*, à la racine du projet :
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. Copiez `.env.example` en `.env` et renseignez vos identifiants Telegram (ou lancez en `--dry-run` sans Telegram).
4. Exemples de commandes :
   ```powershell
   # Test rapide sur 2 actions sans envoyer sur Telegram
   python -m scanner --tickers AIR.PA,AAPL --timeframe 1d --dry-run

   # Scan complet Europe en journalier
   python -m scanner --region europe --timeframe 1d

   # Scan limité à deux indices
   python -m scanner --region europe --indices cac40,dax40 --timeframe 1d

   # Lancer les tests unitaires
   pytest -v
   ```

---

## Auto-hébergement avec Docker (optionnel)

Si vous souhaitez héberger le scanner sur un NAS, un Raspberry Pi ou un VPS :

1. Copiez `.env.example` en `.env` et complétez `TELEGRAM_BOT_TOKEN` et `TELEGRAM_CHAT_ID`.
2. Construisez l'image et lancez un scan :
   ```bash
   docker compose build
   docker compose run --rm scanner --region europe --timeframe 1d
   ```
3. Les dossiers `state/`, `docs/` et `data/` sont montés en volumes afin de conserver l'historique, les graphiques et le cache d'univers entre deux exécutions. Il suffit ensuite d'appeler `docker compose run --rm scanner ...` depuis votre `crontab` système.
