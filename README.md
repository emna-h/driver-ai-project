Driver AI – Hack for Good 4.0
Système intelligent d’assistance à la conduite basé sur l’IA et la télématique

1. Objectif du projet:
Ce projet vise à exploiter la télématique automobile et l’intelligence artificielle pour :
.analyser le comportement du conducteur
.estimer son niveau de risque
.détecter les mauvaises habitudes
.encourager une conduite plus responsable
.optimiser la consommation de carburant (écoconduite)

2. Axes de travail:

1) Analyse comportementale du conducteur
Collecte de données simulées représentant les capteurs suivants :
.accéléromètre
.gyroscope
.caméra (absente mais simulée par des features)
.capteurs tactiles sur volant
.ultrasons
.GPS
Un modèle IA prédit :
la Probabilité de comportement à risque
(0 = normal, 1 = dangereux)

2) Écoconduite

Analyse des paramètres :
.vitesse moyenne et maximale
.accélération
.freinage brusque
.stabilité de trajectoire
.durée du trajet
.consommation estimée

Un modèle IA permet :
--> l'estimation de la consommation de carburant
--> la détection des cas de surconsommation


3. Structure generale : 

driver-ai-project/
├── data/                   
├── src/
│   ├── preprocessing/       
│   ├── models/              
│   └── api_demo.py          
├── notebooks/               
├── docs/                    
├── prototype/               
├── main.py                  
├── requirements.txt         
└── README.md

4. Modèles utilisés:

* Modèle 1 : Risk Behavior Model
Type : RandomForestClassifier
Sortie : risk_score ∈ [0,1]

* Modèle 2 : Eco Consumption Model
Type : RandomForestRegressor
Sortie : fuel_pred_l (litres consommés)

--Démonstration API (FastAPI):
Une API minimaliste est fournie :
POST /predict/risk : renvoie le score de risque
POST /predict/eco : renvoie la consommation estimée

5. Notebooks inclus:
   1. behavior_model_demo.ipynb
   2. eco_model_demo.ipynb

Ils contiennent :
- l’entraînement des modèles
- les visualisations
- les métriques
- des explications pédagogiques