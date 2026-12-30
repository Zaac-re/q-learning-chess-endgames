# Q-learning tabulaire pour la finale d’échecs roi et dame contre roi

**Projet 15 RL1a**  
**Auteurs :** Zakaria et Abdrahim  
**Date :** novembre 2026

## Résumé

Ce projet étudie si le Q-learning tabulaire peut apprendre à mater dans des positions de finale roi et dame contre roi (KQK), face à un moteur d’échecs libre. Les Blancs sont contrôlés par l’agent apprenant et les Noirs par Stockfish 17.1 via le protocole UCI. Nous avons mis en œuvre le filtrage des coups légaux, une stratégie d’exploration epsilon-greedy, la mise à jour temporelle Q, un ensemble fixe de positions d’entraînement, plusieurs variantes de récompense, une récompense de progression par potentiel et la canonicalisation des symétries de l’échiquier. Quatre versions expérimentales ont utilisé trois graines aléatoires, des points de contrôle de 100 à 3 000 épisodes et deux niveaux de force Stockfish. Le budget total est de 27 000 épisodes d’entraînement et de 4 488 parties d’évaluation.

Avec le protocole final qui exploite les symétries, l’agent n’a pas résolu KQK : il a maté Stockfish dans 0 partie sur 120 au niveau 5 et dans 0 sur 120 au niveau 10 sur les positions réservées à l’évaluation. Toutes ces parties se sont terminées par une nulle. L’agent a également fait nulle dans les 36 parties finales issues de l’ensemble d’entraînement réutilisé. Ce résultat négatif est utile : la gestion des coups légaux et un grand nombre d’épisodes ne suffisent pas lorsque les valeurs état-action sont peu denses, que la récompense arrive tard et que l’adversaire évite les erreurs. Les changements de récompense et la symétrie ont réduit certaines difficultés d’implémentation, sans produire de conversion fiable.

## 1. Objectif et périmètre

Le sujet demande une étude pratique de finales simples, en particulier KQK, afin d’examiner les possibilités et les limites du Q-learning. Il mentionne aussi la finale plus complexe roi et dame contre roi et pion, ainsi qu’une éventuelle extension au deep Q-learning. Le présent rapport termine l’étude KQK. Il ne prétend pas résoudre toutes les positions légales KQK et ne met en œuvre ni la finale avec pion ni un réseau de neurones.

La question principale est la suivante : **après un entraînement sur un petit ensemble de positions KQK, une politique Q-learning tabulaire peut-elle obtenir plus de mats qu’une politique blanche choisissant un coup légal au hasard contre les mêmes réglages Stockfish ?** Nous examinons aussi si la modification de la récompense et le partage d’expérience entre positions symétriques améliorent les résultats. Le critère de comparaison porte sur les taux de mat et de nulle, ainsi que sur la longueur des parties, à la fois sur les positions d’entraînement réutilisées et sur des positions distinctes réservées à l’évaluation.

Stockfish joue les Noirs pendant l’entraînement et l’évaluation. Il ne choisit pas les coups des Blancs et ne fournit pas de coups de référence. L’agent reste donc un agent Q-learning qui interagit avec un moteur adverse. La force Stockfish est limitée pour contrôler l’expérience ; les résultats ne représentent pas une performance contre un moteur de tournoi sans limitation.

## 2. Formulation mathématique

### 2.1 Processus de décision markovien

Nous modélisons les décisions de l’agent par un processus de décision markovien (MDP) actualisé, défini par l’espace d’états S, l’ensemble des actions légales A(s), la distribution de transition P(s' | s,a), la récompense R(s,a,s') et le facteur d’actualisation gamma. Une transition de l’agent comprend un coup blanc suivi d’une réponse noire de Stockfish. L’agent ne choisit donc qu’à ses propres tours ; la réponse de Stockfish fait partie de la transition de l’environnement.

L’état compact de l’échiquier est

\[
s=(k_W,q_W,k_B),
\]

où chaque terme désigne une case parmi 0 et 63, respectivement pour le roi blanc, la dame blanche et le roi noir. Dans la version finale, le triplet est transformé en représentant canonique parmi les huit rotations et réflexions de l’échiquier (le groupe diédral D4). Les cases de départ et d’arrivée d’un coup UCI sont transformées de la même façon. Les positions symétriques partagent ainsi une entrée de table tout en conservant la correspondance des coups légaux.

`python-chess` génère les actions légales. Aucun coup illégal n’est appliqué à l’échiquier ni envoyé au moteur. Une position sans coup légal est terminale : si les Noirs sont au trait, l’échec et mat est une victoire blanche ; le pat est une nulle. La prise de la dame, qui laisse deux rois seuls, est également une nulle. La bibliothèque reconnaît les demandes de nulle par répétition et par la règle des cinquante coups.

Avant les contraintes de légalité, les trois pièces distinctes permettent 64 × 63 × 62 = 249 984 triplets ordonnés de cases. Seule une partie correspond à des positions légales, et les positions légales n’ont pas toutes le même nombre de coups. La table Q doit donc mémoriser un ensemble d’actions de taille variable pour chaque état visité. Contrairement à un approximant neuronal, une table ne peut pas déduire qu’une position voisine devrait avoir des valeurs similaires. Dans un état jamais visité, les actions légales ont toutes une valeur initiale nulle ; le premier choix revient donc à un départage aléatoire, sauf si l’exploration ou une transition déjà apprise apporte de l’information.

### 2.2 Mise à jour du Q-learning

Pour chaque paire état-action observée, la table mémorise une estimation Q(s,a) du rendement actualisé attendu. Après le choix de a_t, la réception de la récompense r_(t+1) et l’arrivée à l’état s_(t+1), où les Blancs doivent jouer, la mise à jour est :

\[
Q_{t+1}(s_t,a_t)=Q_t(s_t,a_t)+\alpha\left[r_{t+1}+\gamma\max_{a'\in A(s_{t+1})}Q_t(s_{t+1},a')-Q_t(s_t,a_t)\right].
\]

Pour une transition terminale, la valeur future vaut zéro. Nous utilisons α = 0,15 et γ = 0,98. La politique de comportement est epsilon-greedy : avec une probabilité ε, l’agent choisit un coup légal aléatoire ; sinon, il choisit un coup ayant la plus grande valeur Q, avec départage aléatoire. ε décroît linéairement de 1,0 à 0,05 pendant chaque entraînement. Le Q-learning est hors politique (off-policy), car sa mise à jour utilise la valeur maximale de l’action suivante même si l’exploration choisit une autre action [1, 2].

La convergence théorique du Q-learning tabulaire suppose que chaque paire état-action soit échantillonnée à répétition, que le taux d’apprentissage respecte certaines conditions et que l’état du MDP contienne l’information nécessaire pour prévoir la transition et la récompense [1]. Notre entraînement fini ne respecte pas ces conditions : seule une fraction des positions légales est visitée, le calendrier d’exploration est fixé et l’historique des nulles ne fait pas partie de la clé de table. Le théorème ne garantit donc pas que la table apprise soit optimale. Il explique pourquoi augmenter simplement le nombre d’épisodes ne corrige pas nécessairement les problèmes de représentation ou de couverture.

### 2.3 Récompenses et façonnage

Le premier essai attribuait +1 au mat, 0 à la nulle, −1 à une défaite blanche et −0,01 à chaque décision blanche non terminale. Cette pénalité par coup rendait une nulle rapide plus intéressante qu’une ligne non apprise pouvant mener au mat. La deuxième version a fixé la récompense de nulle à −1 et supprimé la pénalité par coup. Les versions suivantes ont rétabli une récompense de nulle égale à 0, sans pénalité par coup, puis ajouté un façonnage fondé sur un potentiel :

\[
F(s,s')=\gamma\Phi(s')-\Phi(s), \qquad
\Phi(s)=-0.10d_{bord}(k_B)-0.05d_{R}(k_W,k_B).
\]

Ici, d_bord est la distance de Chebyshev du roi noir au bord le plus proche et d_R la distance de Chebyshev entre les deux rois. Le terme de façonnage fournit un signal plus fréquent pour pousser le roi noir vers le bord et rapprocher le roi blanc. Le façonnage par potentiel possède un résultat d’invariance de politique sous certaines hypothèses, notamment un état MDP complet et des potentiels terminaux cohérents [9]. Ces hypothèses ne sont pas entièrement satisfaites, car notre état compact omet l’historique de répétition et l’horloge des cinquante coups. Nous traitons donc le façonnage comme une heuristique expérimentale, et non comme une preuve de préservation de la politique optimale.

## 3. Environnement et implémentation

La logique de l’échiquier et la génération des coups légaux reposent sur `python-chess` 1.999 (paquet `chess` 1.11.2). Stockfish 17.1 est lancé localement comme processus UCI. Le projet officiel décrit Stockfish comme un moteur libre et open source et distribue la version 17.1 sous licence GPL-3.0 [3]. UCI est l’interface de communication moteur prise en charge par `python-chess` [4]. Le dépôt ne redistribue pas le binaire Stockfish ; le README explique comment obtenir une version officielle compatible.

L’agent joue les Blancs et le moteur les Noirs. Le moteur utilise un thread, une table de hachage de 64 Mo, une profondeur de recherche fixe de 4 et le niveau de compétence Stockfish 5 pendant l’entraînement. L’évaluation utilise les niveaux 5 et 10 à la même profondeur. Ces paramètres rendent les expériences réalisables et ajoutent une condition d’évaluation plus difficile, mais le niveau de compétence n’est pas une estimation Elo étalonnée. Le choix de coups de Stockfish limité en compétence peut aussi être stochastique ; une graine Python fixe ne garantit donc pas des parties identiques bit à bit.

Chaque épisode commence par l’une de 12 positions KQK légales fixes, établies avec une graine de construction fixe. Réutiliser cet ensemble permet à la table d’accumuler de l’expérience sur les mêmes départs. L’ensemble réservé à l’évaluation comprend 40 positions KQK légales distinctes par graine Python. Une partie s’arrête à un résultat terminal d’échecs ou à 200 demi-coups. Avec les nulles réclamables activées, les parties observées se terminent avant cette limite. Chaque partie est enregistrée dans `evaluation_games.csv` ; les comptes aux points de contrôle, configurations, résumés et tables Q compressées sont également conservés.

Le programme Python s’organise autour de quatre opérations : générer ou charger un échiquier KQK, convertir les actions légales dans le repère canonique de symétrie, jouer le coup de l’agent puis la réponse Stockfish, et mettre à jour la table Q. Le programme sauvegarde une table JSON compressée à chaque point de contrôle. Les dossiers de sortie préservent les quatre versions expérimentales afin de comparer les changements de récompense et de représentation.

À chaque itération d’entraînement, le programme choisit l’un des 12 FEN d’entraînement, calcule les coups blancs légaux, les convertit dans le repère canonique puis applique la politique epsilon-greedy. Il joue ce coup, vérifie si la partie est terminée et, sinon, demande une réponse Stockfish à profondeur 4. Il calcule ensuite la récompense de mat, de nulle ou de continuation, ajoute éventuellement la différence de potentiel et effectue une mise à jour Q. Le processus continue jusqu’à la fin de la partie. Le moteur reste actif entre les épisodes pour éviter de payer son démarrage UCI à chaque coup ; son niveau d’entraînement est rétabli explicitement après chaque évaluation pour éviter qu’un réglage d’évaluation ne contamine les épisodes suivants.

Pendant l’évaluation, l’exploration est désactivée. La même table Q choisit un coup légal glouton, tandis que Stockfish répond au niveau demandé. L’évaluation sur l’ensemble d’entraînement indique si l’agent a appris les départs répétés. L’évaluation sur les positions réservées mesure le transfert vers de nouvelles dispositions. Nous gardons ces questions séparées, car un bon score sur les seuls départs d’entraînement pourrait simplement refléter une mémorisation.

## 4. Plan expérimental

Chaque expérience utilise les graines Python 7, 21 et 42. Les deux premières versions entraînent 1 500 épisodes par graine et sauvegardent les points de contrôle à 100, 500 et 1 500 épisodes. Les versions suivantes entraînent 3 000 épisodes par graine, avec des sauvegardes à 100, 500, 1 500 et 3 000 épisodes. Chaque table sauvegardée est testée sur 40 positions réservées par graine, contre Stockfish aux niveaux 5 et 10. Les versions ultérieures testent aussi les 12 positions d’entraînement. Un agent blanc choisissant un coup légal au hasard sert de référence au niveau 5.

| Version | Épisodes par graine | Modification de récompense / représentation | Évaluation |
|---|---:|---|---|
| Essai pilote | 1 500 | Nulle = 0 ; coup non terminal = −0,01 | 40 départs réservés par graine, niveaux 5 et 10 |
| Révision récompense | 1 500 | Nulle = −1 ; pénalité par coup = 0 | Même protocole sur les positions réservées |
| Façonnage | 3 000 | Nulle = 0 ; pénalité = 0 ; façonnage par potentiel | Ensemble d’entraînement et positions réservées, niveaux 5 et 10 |
| Symétrie | 3 000 | Même façonnage, plus canonicalisation D4 des états et actions | Même protocole sur positions connues et réservées |

Au total, les quatre versions ont exécuté 27 000 épisodes d’entraînement et 4 488 parties d’évaluation, en comptant les évaluations répétées aux points de contrôle. Les mesures principales sont les mats blancs, les nulles, les mats noirs, les parties arrêtées à la limite de coups et le nombre moyen de demi-coups. Le score utilisé est ((W+0,5D)/N), où (W) représente les victoires blanches, (D) les nulles et (N) le nombre de parties. Dans cette finale KQK, un score de 0,5 correspond donc à une série de nulles.

Les points de contrôle décrivent une progression mais ne sont pas des échantillons indépendants : les mêmes positions sont réévaluées et chaque table ultérieure contient l’expérience d’entraînement antérieure. Nous ne regroupons donc pas toutes les parties des points de contrôle dans un test statistique unique. Pour la comparaison finale, nous présentons séparément le dernier point de contrôle de chaque version, avec le nombre de parties et les résultats. Les trois graines modifient l’exploration initiale et le départage des coups ; Stockfish peut ajouter une variabilité supplémentaire.

## 5. Résultats

La version finale, avec façonnage et canonicalisation des symétries, a fait nulle dans toutes les parties aux deux niveaux d’évaluation. Sur les positions réservées, les Blancs ont obtenu 0 victoire, 120 nulles et 0 défaite contre le niveau 5, et le même bilan 0/120/0 contre le niveau 10. Sur les 12 départs d’entraînement réutilisés, la politique finale a fait nulle dans les 36 parties au niveau 5 et dans les 36 au niveau 10. Dans cette version finale, la référence blanche aléatoire a également fait nulle dans les 36 parties de l’ensemble d’entraînement et dans les 120 parties réservées contre le niveau 5.

| Dernier point de contrôle (3 000 épisodes) | Adversaire | Victoires blanches | Nulles | Défaites blanches | Demi-coups moyens |
|---|---:|---:|---:|---:|---:|
| Départs d’entraînement, 36 parties | Stockfish niveau 5 | 0 | 36 | 0 | 20,8 |
| Départs réservés, 120 parties | Stockfish niveau 5 | 0 | 120 | 0 | 25,6 |
| Départs d’entraînement, 36 parties | Stockfish niveau 10 | 0 | 36 | 0 | 19,5 |
| Départs réservés, 120 parties | Stockfish niveau 10 | 0 | 120 | 0 | 26,9 |
| Blancs aléatoires, départs réservés, 120 parties | Stockfish niveau 5 | 0 | 120 | 0 | 27,2 |

Les essais de récompense n’ont pas montré de gain fiable. À 1 500 épisodes par graine, l’essai pilote a obtenu 0/120 victoires contre le niveau 5 et 1/120 contre le niveau 10 ; sa référence aléatoire a gagné 2/120 contre le niveau 5. La version pénalisant la nulle a obtenu 2/120 victoires contre chacun des deux niveaux, tandis que sa référence aléatoire a gagné 1/120 au niveau 5. À 3 000 épisodes, la version avec façonnage a obtenu 1/120 victoire contre le niveau 5 et 1/120 contre le niveau 10 sur les positions réservées. Elle a obtenu 0/36 sur les positions d’entraînement aux deux niveaux. La version finale avec symétrie revient à zéro victoire. Ces très petits nombres de victoires ne démontrent pas de supériorité sur le jeu aléatoire.

Zéro victoire en 120 parties ne prouve pas que la probabilité réelle de gagner est exactement nulle. La « règle de trois » donne une borne supérieure approximative de 3/120 = 2,5 % à 95 % lorsqu’aucune victoire n’est observée, sous l’hypothèse de parties de Bernoulli indépendantes. Cette échelle aide à interpréter le résultat final 0/120, mais ne constitue pas un intervalle formel pour toute l’expérience : les positions de départ sont échantillonnées, Stockfish peut être stochastique et les évaluations successives réutilisent des positions. De même, une ou deux victoires sur 120 parties restent très incertaines et ne doivent pas être considérées comme une amélioration fiable.

Dans la version finale, la graine 7 a visité 13 665 états canoniques après 3 000 épisodes, contre 17 442 états bruts dans la version de façonnage correspondante sans symétrie. Cela représente une réduction d’environ 22 % pour cette graine, sans amélioration du taux final de mat. Au dernier point de contrôle, la politique a aussi fait nulle plus rapidement que la référence aléatoire sur les positions d’entraînement (20,8 contre 26,9 demi-coups au niveau 5). Cela indique qu’elle a appris des comportements produisant des nulles, et non une conversion fiable.

Tous les résultats se trouvent dans `results*/evaluation_summary.json`. Les lignes partie par partie figurent dans `evaluation_games.csv`, et les durées des points de contrôle ainsi que les nombres d’états dans `training_checkpoints.csv`. Ces fichiers sont les sources des valeurs présentées ci-dessus.

## 6. Difficultés, échecs et interprétation

### Récompenses rares et tendance à chercher la nulle

Le mat est un événement terminal rare parmi les nombreuses séquences de coups légales. Dans l’essai pilote, la pénalité négative par coup a créé un deuxième problème : avant d’apprendre une ligne gagnante, l’agent pouvait estimer qu’une nulle immédiate valait mieux que de continuer. Nous avons supprimé la pénalité et testé une récompense négative pour la nulle. Cette modification a produit quelques mats dans certains lots de positions réservées, mais les résultats variaient selon les graines et les points de contrôle.

### Taille de l’espace d’états et généralisation

Même avec trois pièces seulement, les triplets de cases bruts autorisent environ 64 × 63 × 62 placements avant d’exclure les positions illégales. Le nombre de valeurs d’action est encore plus grand, car chaque état peut avoir plusieurs coups légaux. Le Q-learning tabulaire ne peut pas attribuer une valeur à un nouvel échiquier à partir d’un échiquier ressemblant : les paires état-action inédites commencent à leur valeur par défaut. La transformation finale des états et actions partage l’expérience entre les positions réfléchies et tournées et réduit le nombre d’états enregistrés. Elle ne généralise toutefois pas entre des positions de géométrie différente. L’absence de gain mesurable confirme que la symétrie seule ne suffisait pas avec ce budget d’entraînement.

### Force de l’adversaire et bruit d’évaluation

Au niveau 5, Stockfish défendait déjà assez bien pour que la plupart des parties se terminent par une nulle. Le niveau 10 était plus difficile et produisait lui aussi presque uniquement des nulles. Le choix de coups de Stockfish limité en compétence peut parfois être moins fort ; quelques victoires peuvent donc varier d’une exécution à l’autre. Avec 120 parties réservées par version et par niveau, il est impossible de distinguer de manière fiable 0, 1 ou 2 victoires dues au hasard. Nous présentons les décomptes sans leur attribuer une signification statistique qu’ils ne justifient pas.

### Limite de l’état markovien

La table mémorise l’emplacement des pièces, mais pas tout l’historique nécessaire aux règles de nulle. La répétition triple dépend des positions précédentes ; la règle des cinquante coups dépend du compteur de demi-coups. Comme l’environnement reconnaît les nulles réclamables, deux configurations identiques peuvent avoir des suites différentes selon leur historique. L’état compact ne respecte donc pas strictement l’hypothèse markovienne et peut ajouter du bruit aux estimations Q. Un état plus complet inclurait le compteur des cinquante coups et un résumé des répétitions, au prix d’un espace d’états encore plus grand.

### Menaces à la validité

L’adversaire est une seule version de Stockfish, à deux niveaux de compétence et à profondeur 4. Ce protocole permet une comparaison contrôlée, mais ne mesure pas la performance contre un moteur à pleine puissance, un humain ou toutes les défenses légales. Les 12 positions d’entraînement et les 40 positions réservées par graine ne couvrent qu’une petite partie de la géométrie KQK. Les résultats peuvent changer avec une autre distribution de départs. De plus, il s’agit d’une tâche de conversion à agent unique où les Blancs apprennent toujours ; le protocole n’entraîne pas un défenseur noir et n’alterne pas les couleurs. L’évaluation décrit donc cet agent et ce protocole, pas toutes les représentations tabulaires possibles de KQK.

La référence aléatoire n’est pas une politique d’échecs forte. Elle sert à vérifier si les valeurs Q améliorent le choix uniforme parmi les coups légaux. Une référence distincte plus forte pourrait utiliser Stockfish avec les Blancs, ou une table de finales KQK lorsqu’elle est disponible. Nous n’avons pas ajouté ces comparaisons, car l’objectif était de garder Stockfish comme adversaire et d’évaluer ce que le Q-learning a effectivement appris. Un résultat composé uniquement de nulles montre donc que l’apprentissage n’a pas été démontré dans ce test ; cela ne signifie pas que KQK est intrinsèquement impossible à résoudre par apprentissage par renforcement.

### Difficultés surmontées

Nous avons remplacé l’adversaire noir aléatoire par un vrai processus Stockfish UCI, généré les actions avec la bibliothèque de règles d’échecs, réutilisé un ensemble fixe de départs, séparé les positions déjà vues des positions réservées à l’évaluation, rétabli le niveau d’entraînement du moteur après les évaluations et appliqué les transformations de symétrie aux états comme aux actions. Ces changements rendent l’expérience mieux définie et plus reproductible. Ils n’ont toutefois **pas** résolu l’échec central de l’apprentissage. Les données indiquent que cette méthode tabulaire, cette représentation, cet adversaire et ce budget n’ont pas résolu KQK de façon fiable.

## 7. Conclusion et travaux futurs

Ce projet a produit une expérience Q-learning KQK complète face à Stockfish, et non à un adversaire noir aléatoire. L’agent n’a pas obtenu de mats de façon fiable. Le modèle final utilisant la symétrie a fait nulle dans toutes les parties réservées aux deux niveaux Stockfish et a égalé la référence blanche aléatoire lors de l’évaluation finale au niveau 5. Le façonnage par potentiel et la canonicalisation des symétries ont atténué certains obstacles, sans produire de politique fiable pour mater.

Le résultat répond à la question sur les possibilités et les limites : le Q-learning tabulaire est simple à mettre en œuvre et peut stocker des valeurs pour les actions légales, mais les tables à états exacts apprennent lentement avec une récompense de mat rare et généralisent mal aux configurations inédites. Une prochaine étape serait de comparer un approximant plus puissant ou des caractéristiques structurées contre le même adversaire et le même ensemble de positions, avec davantage de graines et des intervalles de confiance. Le deep Q-learning devrait constituer une expérience distincte dotée d’une référence contrôlée. La finale KQK contre KQP reste hors du périmètre terminé, car la promotion du pion ajoute de nouveaux états, actions et résultats terminaux.

## Références

1. C. J. C. H. Watkins et P. Dayan, « Q-learning », *Machine Learning*, vol. 8, p. 279–292, 1992. [Article](https://www.gatsby.ucl.ac.uk/~dayan/papers/wd92.html).
2. R. S. Sutton et A. G. Barto, *Reinforcement Learning: An Introduction*, 2e éd., MIT Press, 2018. [Page de l’éditeur](https://mitpress.ublish.com/book/reinforcement-learning-an-introduction-2).
3. Équipe officielle Stockfish, « Stockfish 17.1 », notes de version et binaires officiels, 2025. [Version](https://github.com/official-stockfish/Stockfish/releases/tag/sf_17.1).
4. Documentation `python-chess`, « Communication avec les moteurs UCI/XBoard ». [Documentation](https://python-chess.readthedocs.io/en/latest/engine.html).
5. A.-I. Boar, *Solving Chess Endgames Using Q Learning*, mémoire de licence, université de Groningue, 2022. Référence 32 du sujet. [Notice](https://fse.studenttheses.ub.rug.nl/28405/).
6. M. Sabatelli et al., « A Reinforcement Learning Approach for Solving Chess Endgames », dépôt source. Référence 33 du sujet. [Dépôt GitHub](https://github.com/paintception/A-Reinforcement-Learning-Approach-for-Solving-Chess-Endgames).
7. FreeCodeCamp, « Create a self-playing AI chess engine from scratch ». Référence 35 du sujet. [Tutoriel](https://www.freecodecamp.org/news/create-a-self-playing-ai-chess-engine-from-scratch/).
8. `gym-chess`, environnements d’échecs pour OpenAI Gym. Référence 38 du sujet. [Page du paquet](https://pypi.org/project/gym-chess/). Ce projet utilise directement `python-chess` et UCI plutôt que l’interface Gym facultative.
9. A. Y. Ng, D. Harada et S. Russell, « Policy invariance under reward transformations: Theory and application to reward shaping », ICML, 1999. [Article](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf).
