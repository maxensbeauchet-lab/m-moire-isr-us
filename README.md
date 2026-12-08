# Gestion active sous contrainte du label ISR
## Création d’alpha, coûts et complémentarité avec la gestion passive

Maxens Beauchet · Mémoire de recherche · MBA 2 Trading & Finance de marché

Ce dépôt accompagne le chapitre 4 du mémoire. Le script [analyses_isr.py](./analyses_isr.py) regroupe les calculs des six hypothèses dans leur ordre d’apparition. Cliquer sur une hypothèse pour ouvrir le passage correspondant du code.

| Code | Section du mémoire | Résultats associés |
|---|---|---|
| [H1](./analyses_isr.py#L23) | 4.1.2. Composition et concentration | Tableaux 4.1 à 4.3 |
| [H2](./analyses_isr.py#L84) | 4.1.3. Performances nettes et différences de Sharpe | Tableaux 4.4 et 4.5 |
| [H3](./analyses_isr.py#L181) | 4.1.4. Expositions aux facteurs et alphas nets | Tableaux 4.6 à 4.8, figure 4.1 |
| [H4](./analyses_isr.py#L283) | 4.1.5. Stabilité et complémentarité hors estimation | Tableau 4.9 |
| [H5](./analyses_isr.py#L415) | 4.1.6. Résultats des allocations | Tableaux 4.10 et 4.11, figure 4.2 |
| [H6](./analyses_isr.py#L528) | 4.1.7. Effet des coûts de réallocation | Tableaux 4.12 et 4.13, figure 4.3 |

### Refaire un calcul

Les observations Bloomberg et les fichiers de travail contenant les séries individuelles sont conservés par l’auteur. H1 se calcule à partir des positions qualifiées du classeur v7 du 20 octobre 2026. Pour H2 à H6, le script lit les entrées et le protocole de l’archive de recherche correspondante.

Dans un environnement Python 3.12, installer les dépendances utilisées pour vérifier les calculs.

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 openpyxl==3.1.5
```

**H1.** Indiquer le chemin du classeur privé.

```bash
python analyses_isr.py H1 --classeur "/chemin/Base_analyse_ISR_v1.xlsx" --sortie sorties/H1
```

**H2 à H6.** Indiquer le dossier local contenant les ZIP de reproduction. Exemple pour H3 avec le fichier `Reproduction_H3.zip`.

```bash
python analyses_isr.py H3 --archives "/chemin/archives" --sortie sorties/H3
```

Remplacer `H3` par l’hypothèse souhaitée et choisir un nouveau dossier de sortie à chaque exécution. Le script y enregistre les résultats détaillés. Les rendements et les poids sont exprimés en fractions. Les coûts de transaction H6 sont indiqués en points de base par jambe.

### Vérification

Les résultats de H1 ont été rapprochés des tableaux du classeur. Les résultats numériques de H2 à H6 ont été reproduits sur les cinq archives d’origine. Sous H5, la valeur technique 1 utilisée dans la correction de Holm pour le test dégénéré A02/B02 se lit « non estimable », conformément au tableau 4.11.
